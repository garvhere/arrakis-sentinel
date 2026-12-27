"""Export the world-service contract for the frontend.

Writes artifacts/schema/openapi.json (run openapi-typescript on it) and
artifacts/schema/snapshot.schema.json / world.schema.json (JSON Schema).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sentinel_world.api.main import app  # noqa: E402
from sentinel_world.api.schemas import Snapshot, TapeMeta, WorldStatic  # noqa: E402


def main() -> None:
    out = ROOT / "artifacts" / "schema"
    out.mkdir(parents=True, exist_ok=True)
    (out / "openapi.json").write_text(json.dumps(app.openapi(), indent=2))
    (out / "snapshot.schema.json").write_text(json.dumps(Snapshot.model_json_schema(by_alias=True), indent=2))
    (out / "world.schema.json").write_text(json.dumps(WorldStatic.model_json_schema(), indent=2))
    (out / "tape_meta.schema.json").write_text(json.dumps(TapeMeta.model_json_schema(), indent=2))
    print(f"wrote {out}/openapi.json and JSON Schemas")


if __name__ == "__main__":
    main()
