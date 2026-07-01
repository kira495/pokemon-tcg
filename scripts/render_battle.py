from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


HEROZ_REPLAY_URL = "https://ptcgvis.heroz.jp/Visualizer/Replay/0"


def extract_visualize_payload(data: Any) -> Any:
    """Return CABT visualize payload from a full replay or direct visualize JSON."""
    if isinstance(data, dict) and "steps" in data:
        return data["steps"][0][0]["visualize"]
    return data


def viewer_html(payload: Any, title: str = "CABT Battle Viewer") -> str:
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    escaped_payload = html.escape(payload_json, quote=False)
    escaped_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>{escaped_title}</title>
    <style>
        body {{
            margin: 0;
            min-height: 100vh;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            background: #f7f7f4;
            color: #202020;
            display: grid;
            place-items: center;
        }}
        main {{
            width: min(680px, calc(100vw - 32px));
            padding: 28px;
            border: 1px solid #d8d8d0;
            background: #ffffff;
            border-radius: 8px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.08);
        }}
        h1 {{
            margin: 0 0 16px;
            font-size: 24px;
            line-height: 1.2;
        }}
        p {{
            margin: 0 0 18px;
            line-height: 1.5;
        }}
        button, input::file-selector-button {{
            border: 1px solid #1f5f8b;
            background: #1f5f8b;
            color: white;
            border-radius: 6px;
            padding: 9px 13px;
            font: inherit;
            cursor: pointer;
        }}
        input {{
            display: block;
            margin-top: 14px;
            max-width: 100%;
        }}
    </style>
</head>
<body>
    <main>
        <h1>{escaped_title}</h1>
        <p>Open the embedded replay, or choose another replay JSON / visualize JSON file.</p>
        <button id="openEmbedded">Open embedded replay</button>
        <input type="file" id="fileInput" accept=".json,application/json">
    </main>
    <script type="application/json" id="embeddedPayload">{escaped_payload}</script>
    <script>
        function submitPayload(value) {{
            const input = document.createElement("input");
            input.type = "hidden";
            input.name = "json";
            input.value = value;

            const form = document.createElement("form");
            form.method = "POST";
            form.action = "{HEROZ_REPLAY_URL}";
            form.target = "_blank";
            form.appendChild(input);

            document.body.appendChild(form);
            form.submit();
            form.remove();
        }}

        function normalizeReplayText(text) {{
            const obj = JSON.parse(text);
            if (obj && Object.prototype.hasOwnProperty.call(obj, "steps")) {{
                return JSON.stringify(obj.steps[0][0].visualize);
            }}
            return JSON.stringify(obj);
        }}

        document.getElementById("openEmbedded").addEventListener("click", function() {{
            submitPayload(document.getElementById("embeddedPayload").textContent);
        }});

        document.getElementById("fileInput").addEventListener("change", function(event) {{
            const file = event.target.files[0];
            if (!file) {{
                return;
            }}
            const reader = new FileReader();
            reader.onload = function(e) {{
                submitPayload(normalizeReplayText(e.target.result));
            }};
            reader.readAsText(file);
        }});
    </script>
</body>
</html>
"""


def write_viewer(input_path: Path, output_path: Path, title: str | None = None) -> None:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    payload = extract_visualize_payload(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(viewer_html(payload, title or input_path.stem), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a HEROZ CABT viewer HTML file.")
    parser.add_argument("input", type=Path, help="replay.json or visualize.json")
    parser.add_argument("--out", type=Path, default=None, help="Output viewer HTML path.")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    output_path = args.out or args.input.with_name("viewer.html")
    write_viewer(args.input, output_path, args.title)
    print(output_path)


if __name__ == "__main__":
    main()
