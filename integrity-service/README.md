# Arrakis Sentinel - integrity service (Dev 2)

Transactions, fraud detection, trust, hash-chained ledger, escrow and roles. All data is synthetic.

    pip install -e ".[dev]"
    make check         # lint + tests
    make dev           # API on http://localhost:8002
    make eval          # metrics and fraud loss -> artifacts/eval, docs/EVAL.md
    make record-tapes  # demo tapes for the three policies
    make schema        # artifacts/schema/openapi.json

## For the frontend
- Shape: `sentinel_integrity/schemas.py`. Line up with the world feed by `tick`; entity IDs are shared.
- Ghost vendors (`GHO-..`) appear only in this feed and have no map position.
- `GET /api/state`, `WS /ws` (`{type: "snapshot", data}`), `GET /api/tapes/{name}`, `/api/eval`, `/api/explain/{id}`.
- `POST /api/control`, `/api/inject`, `/api/ledger/edit`, `/api/ledger/acknowledge` need header `x-role: planner`.
- `GET /api/actions` needs `x-role: auditor` or `planner`.
- Tapes are `{meta, frames}`, ticks 1-288. Controls are REST only; the WebSocket only sends.
- Trust: take sensors from the world feed and counterparties from this one.

Role checks and ledger editing are demonstration features, not real security.
