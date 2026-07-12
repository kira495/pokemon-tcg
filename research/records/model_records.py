"""Model experiment persistence (Amendment 2): three distinct kinds, none
mislabeled.

1. *Immutable evidence blobs* — content-addressed report copies at
   ``models/evidence/<sha256>.json``; written once, hash-verified on read.
2. *Append-only status event log* — ``models/<name>.events.jsonl``; each line
   is one event ``{status?, kind, at, evidence_sha256s, git_sha, note}``.
3. *Regenerable summary* — ``models/<name>.experiment.json``; a derived view
   rebuilt from the artifact + deploy manifest + event log + evidence. Safe
   to regenerate, never hand-edited, and NOT append-only.

Model status (experimental / candidate / promoted / rejected / archived)
lives in status events only — model artifacts are never modified. Status
transitions require evidence.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


STATUSES = ("experimental", "candidate", "promoted", "rejected", "archived")

MODELS_DIR_NAME = "models"
EVIDENCE_DIR_NAME = "evidence"


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_sha(root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=False
    )
    return completed.stdout.strip() or None if completed.returncode == 0 else None


class ModelRecords:
    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.evidence_dir = self.models_dir / EVIDENCE_DIR_NAME

    # -- evidence blobs -----------------------------------------------------

    def store_evidence(self, payload: Any, kind: str) -> str:
        """Content-address a report; returns its sha256. Idempotent."""
        wrapped = {"evidence_kind": kind, "payload": payload}
        data = _canonical(wrapped)
        digest = _sha256(data)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        path = self.evidence_dir / f"{digest}.json"
        if not path.exists():
            path.write_bytes(data)
        return digest

    def load_evidence(self, digest: str) -> dict:
        path = self.evidence_dir / f"{digest}.json"
        data = path.read_bytes()
        actual = _sha256(data)
        if actual != digest:
            raise ValueError(
                f"evidence {path} is corrupt: content hashes to {actual[:12]}…, "
                f"expected {digest[:12]}… (evidence blobs are immutable)"
            )
        return json.loads(data)

    # -- append-only event log ----------------------------------------------

    def events_path(self, name: str) -> Path:
        return self.models_dir / f"{name}.events.jsonl"

    def append_event(
        self,
        name: str,
        kind: str,
        status: str | None = None,
        evidence_sha256s: tuple[str, ...] = (),
        note: str = "",
        at: str | None = None,
    ) -> dict:
        if status is not None and status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {STATUSES}")
        if status is not None and not evidence_sha256s:
            raise ValueError(
                f"status change to {status!r} requires evidence (store the gate/eval "
                f"report first and pass its sha256)"
            )
        for digest in evidence_sha256s:
            if not (self.evidence_dir / f"{digest}.json").exists():
                raise ValueError(
                    f"evidence {digest[:12]}… does not exist — store it with "
                    f"store_evidence first"
                )
            self.load_evidence(digest)  # must verify against its hash
        event = {
            "kind": kind,
            "status": status,
            "at": at or datetime.now().isoformat(timespec="seconds"),
            "evidence_sha256s": list(evidence_sha256s),
            "git_sha": git_sha(self.models_dir.parent),
            "note": note,
        }
        path = self.events_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        return event

    def read_events(self, name: str) -> list[dict]:
        path = self.events_path(name)
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def current_status(self, name: str) -> str | None:
        for event in reversed(self.read_events(name)):
            if event.get("status"):
                return event["status"]
        return None

    # -- regenerable summary --------------------------------------------------

    def regenerate_summary(self, name: str) -> Path:
        """Rebuild ``<name>.experiment.json`` from the immutable sources.

        A derived view: safe to regenerate at any time, never hand-edited,
        and not itself append-only.
        """
        artifact_path = self.models_dir / f"{name}.policy.json"
        deploy_path = self.models_dir / f"{name}.deploy.json"
        events = self.read_events(name)

        evidence_index = []
        for event in events:
            for digest in event.get("evidence_sha256s", ()):
                blob = self.load_evidence(digest)
                evidence_index.append(
                    {
                        "sha256": digest,
                        "kind": blob.get("evidence_kind"),
                        "attached_by": event["kind"],
                        "at": event["at"],
                    }
                )

        summary = {
            "_generated": "derived view — regenerate with ModelRecords.regenerate_summary; do not hand-edit",
            "model": name,
            "status": self.current_status(name),
            "artifact": {
                "path": artifact_path.name if artifact_path.exists() else None,
                "sha256": _sha256(artifact_path.read_bytes()) if artifact_path.exists() else None,
            },
            "deploy_manifest": {
                "path": deploy_path.name if deploy_path.exists() else None,
                "sha256": _sha256(deploy_path.read_bytes()) if deploy_path.exists() else None,
            },
            "training": (
                json.loads(artifact_path.read_text(encoding="utf-8")).get("training")
                if artifact_path.exists()
                else None
            ),
            "events": events,
            "evidence": evidence_index,
        }
        out_path = self.models_dir / f"{name}.experiment.json"
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out_path


__all__ = ["ModelRecords", "STATUSES", "git_sha"]
