from __future__ import annotations

import inspect
import re
import unittest
from dataclasses import fields, is_dataclass
from enum import EnumMeta
from pathlib import Path

from pokemon_tcg_ai import (
    actions,
    cabt_identity,
    cabt_protocol,
    card_db,
    events,
    links,
    models,
    observation,
    query_vocabulary,
)
from pokemon_tcg_ai.effects import ir as effect_ir
from pokemon_tcg_ai.effects import schema as effect_schema
from pokemon_tcg_ai.effects.grammar.shared import ExactParse
from pokemon_tcg_ai.policies import base as policy_base
from pokemon_tcg_ai.policies import registry as policy_registry


from tests import ROOT
SCHEMA = ROOT / "docs" / "schema.md"
ARCHITECTURE = ROOT / "docs" / "architecture.md"
README = ROOT / "README.md"
DOCUMENTATION_FILES = (
    README,
    ROOT / "RESEARCH_CORPUS.md",
    ROOT / "docs" / "architecture.md",
    ROOT / "docs" / "schema.md",
    ROOT / "docs" / "heuristic_core.md",
    ROOT / "docs" / "heuristic_search_design.md",
    ROOT / "docs" / "strategic_agent_future_path.md",
    ROOT / "docs" / "chatgpt_heuristics_search_brief.md",
    ROOT / "docs" / "study_notes.md",
    ROOT / "docs" / "insights" / "discord.md",
    ROOT / "docs" / "insights" / "kaggle_discussion.md",
    ROOT / "scripts" / "README.md",
    ROOT / "tests" / "README.md",
    ROOT / "simulator" / "README.md",
    ROOT / "notebook_splits" / "README.md",
    ROOT / "legacy" / "research" / "README.md",
    ROOT / "legacy" / "research" / "discord" / "README.md",
    ROOT / "legacy" / "representation_testing" / "README.md",
    *sorted(
        (ROOT / "legacy" / "representation_testing" / "reports").glob(
            "*.md"
        )
    ),
)

SCHEMA_MODULES = (
    actions,
    cabt_identity,
    cabt_protocol,
    card_db,
    effect_ir,
    effect_schema,
    events,
    links,
    models,
    observation,
    policy_base,
    policy_registry,
    query_vocabulary,
)


def _public_schema_classes(module):
    for name, value in vars(module).items():
        if (
            name.startswith("_")
            or not inspect.isclass(value)
            or value.__module__ != module.__name__
        ):
            continue
        if (
            is_dataclass(value)
            or isinstance(value, EnumMeta)
            or issubclass(value, Exception)
        ):
            yield name, value


class SchemaDocumentationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema_text = SCHEMA.read_text(encoding="utf-8")

    def test_every_public_schema_class_is_named(self) -> None:
        missing = []
        for module in SCHEMA_MODULES:
            for name, _ in _public_schema_classes(module):
                if (
                    f"`{name}`" not in self.schema_text
                    and f"class {name}" not in self.schema_text
                ):
                    missing.append(f"{module.__name__}.{name}")
        if "`ExactParse`" not in self.schema_text:
            missing.append(f"{ExactParse.__module__}.ExactParse")
        self.assertEqual(missing, [])

    def test_every_enum_member_is_named(self) -> None:
        missing: dict[str, list[str]] = {}
        for module in SCHEMA_MODULES:
            for name, value in _public_schema_classes(module):
                if not isinstance(value, EnumMeta):
                    continue
                absent = [
                    member.name
                    for member in value
                    if member.name not in self.schema_text
                ]
                if absent:
                    missing[f"{module.__name__}.{name}"] = absent
        self.assertEqual(missing, {})

    def test_every_public_dataclass_field_is_named(self) -> None:
        missing: dict[str, list[str]] = {}
        for module in SCHEMA_MODULES:
            for name, value in _public_schema_classes(module):
                if not is_dataclass(value):
                    continue
                absent = [
                    field.name
                    for field in fields(value)
                    if field.name not in self.schema_text
                ]
                if absent:
                    missing[f"{module.__name__}.{name}"] = absent
        self.assertEqual(missing, {})

    def test_local_document_links_resolve(self) -> None:
        missing = []
        for source in DOCUMENTATION_FILES:
            text = source.read_text(encoding="utf-8")
            for href in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
                if href.startswith(("http://", "https://", "#")):
                    continue
                path = href.split("#", 1)[0]
                if path and not (source.parent / path).resolve().exists():
                    missing.append(f"{source.relative_to(ROOT)} -> {href}")
        self.assertEqual(missing, [])

    def test_markdown_fences_are_balanced(self) -> None:
        for path in DOCUMENTATION_FILES:
            with self.subTest(path=path.relative_to(ROOT)):
                fences = sum(
                    line.startswith("```")
                    for line in path.read_text(encoding="utf-8").splitlines()
                )
                self.assertEqual(fences % 2, 0)


if __name__ == "__main__":
    unittest.main()
