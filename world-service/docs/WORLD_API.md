# World service contract (for the frontend)

The world service owns the world, threat risk, water, harvest planning, rescue and sensors.
It hands nothing to the integrity service. The frontend lines up the two feeds by `tick`
(same seed, same 15-minute tick clock, same entity IDs from `config/entities.yaml`).

- Base URL: `http://localhost:8001` (`make dev`)
- Pydantic models in `sentinel_world/api/schemas.py` are the only definition of the data shape.
  `make schema` writes `artifacts/schema/openapi.json`; run `openapi-typescript` on it.
- Grids: base64 of a uint8 array, value = round(x * 255), row-major, index = y * 64 + x.
- Positions: float cell coordinates, origin top-left, x right, y down. 1 cell = 1 km. 1 tick = 15 sim minutes.

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Liveness, current tick, which models are loaded |
| `GET /api/world` | Static layers (`elevation_b64`, `dune_b64`, `rock_b64`, `spice_b64`), 14 spice fields, roster, preset labels |
| `GET /api/state` | Current `Snapshot` |
| `POST /api/control` | `{action, value}`: `play`, `pause`, `step` (n), `speed` (1,2,4,8), `reset`, `set_policy` (keeps the tick: replays the same seed and events to it), `set_seed`, `set_preset` (`arrakis`, `mining`), `set_scenario`, `seek` (tick) |
| `POST /api/inject` | `{type, params}` with `storm_front`, `worm_surge`, `sensor_spoof`, `water_diversion`, `supply_cut`. `fraud_burst` and `ledger_tamper` return `{"status": "not_owned"}`: send those to the integrity service |
| `GET /api/explain/{id}` | Sensor: trust history (96 ticks), consistency, z, reasons, neighbours. Harvester: task, cargo, loss info |
| `GET /api/eval` | Model metrics and ablation (`artifacts/eval/*.json`) for the Impact panel |
| `GET /api/tapes`, `GET /api/tapes/{name}` | List and download recorded runs (`baseline`, `sentinel_no_trust`, `sentinel_full`) |
| `POST /api/thumper` | `{cell: [x, y]}` or `{auto: true}` (deploy the recommendation) |
| `GET /api/thumper/recommend` | Recommended thumper cells with expected saving |
| `POST /api/pareto/select` | `{beta, profit}`: apply the weights of one Pareto plan to the live planner |
| `GET /api/replay/{harvester_id}` | Black-box summary of the 24 ticks before a loss (also computable from a tape: `sentinel_world/sim/replay.py`) |
| `POST /api/trust/counterparty` | Optional: `{trust: {id: value}}` pushed from the integrity service; off unless used |
| `GET /api/presets` | Available presets |
| `WS /ws` | Server sends `{"type": "snapshot", "data": Snapshot}` (at most 8 Hz) and `{"type": "event", ...}`. Client sends `{"type": "control", "action", "value"}` or `{"type": "inject", "event", "params"}` |

At 1x the live engine advances 4 ticks per second.

## Snapshot (world part)

| Field | Content |
|---|---|
| `service`, `tick`, `sim_time` (minutes), `speed`, `policy`, `seed` | Clock and active policy |
| `preset` | Name, entity aliases (e.g. harvester -> "Haul truck" in the mining preset), hazard label, currency |
| `risk_b64`, `risk_hi_b64`, `storm_b64` | Risk index R, its 90% upper bound R_hi, storm intensity. Baseline makes no forecasts; its risk grid is a display-only shadow forecast |
| `entities[]` | Outposts (pop, `tank_l`, `cap_l`, `forecast` p10/p50/p90 at +24 ticks, `shortage`), refineries, depots and vendors (`stock_kl`), brokers, harvesters (`task`, `route`, `cargo_t`, `fuel`, `field`, `dest`, `replanned_at`, `lost_cause`), carriers (`task`, `load_kl`, `route`), sensors (`reading`, `consistency`, `z`, `flagged`, `trust`), rescuers (`task`, `target`). `status` is `ok`, `degraded`, `quarantined`, `lost` or `offline` |
| `hotspots[]` | Top 8 cells: `cell`, `p` (probability of a worm event in the 3x3 area within 2 h), `r` (index), `eta_ticks` (ticks to a 25% chance), `drivers`, `label` |
| `shipments[]` | Active water flows: `from`, `to`, `kl`, `carrier`, `phase`, `route` |
| `alerts[]` | Last 24: `id`, `severity`, `text`, `entity_id`, `tick` |
| `kpis` | Spice delivered, harvesters lost (worm / storm), shortage hours, saved, thumpers, spoofs caught, active harvesters, min water days, mission health 0-100, sensors quarantined / offline |
| `kpis_solari` | Revenue, fuel, replacement, thumpers, water purchase, shortage penalty, net profit (fraud loss comes from the integrity service), harvesters saved, water per kg, recycling index |
| `active_events[]`, `worm_events[]`, `storms[]` | Injected events in effect; worm events this tick (for the ripple); storm centres |
| `thumpers[]`, `rescue`, `pareto[]` | Active thumpers; rescue assignments and unsaved list with shortfall; non-dominated plans |
| `imputed_cells[]`, `sensor_sites[]` | Cells filled from neighbours; recommended new sensor sites with coverage gain |
| `assumptions`, `model` | Modelling assumptions shown on the Impact panel; which models are loaded |

## Tapes

`artifacts/tapes/<policy>.json.gz` = `{meta: {seed, policy, ticks, tape_hash, scenario, preset, service}, world: WorldStatic, frames: Snapshot[]}`.
`tape_hash` is the SHA-256 of the canonical JSON of the frames (floats rounded to 4 decimals, keys sorted).
`<policy>.meta.json` next to each tape lists losses, black-box headlines and spoof catch ticks.
