# Dependencies - world service

| Package | Why | Notes |
|---|---|---|
| numpy, scipy | Simulation fields, Dijkstra (`scipy.sparse.csgraph`), Hungarian (`linear_sum_assignment`), HiGHS LP (`linprog`), Clopper-Pearson (`scipy.stats.beta`) | In PLAN section 5 |
| scikit-learn | `HistGradientBoostingClassifier` (risk), quantile `HistGradientBoostingRegressor` (water), `IsotonicRegression`, metrics | In PLAN section 5 |
| pydantic v2 | Snapshot / world / request models; preset validation | In PLAN section 5 |
| fastapi, uvicorn | REST + WebSocket | In PLAN section 5 |
| PyYAML | params.yaml, presets, scenario files | In PLAN 5.1 |
| threadpoolctl | Lets training use both cores while inference stays single-threaded (installed with scikit-learn) | Transitive dependency, pinned explicitly |
| pytest, httpx, ruff | Tests, API test client, lint | Dev only |

Not used, on purpose: networkx (no graph algorithms needed on the world side; rings and cycles are the
integrity service's), any deep-learning framework, any chart library.

Deviation from PLAN section 5: none in libraries. Method changes are listed in `docs/EVAL_NOTES.md`.

Data: NASA POWER daily weather (climate parameters only), fetched once by `scripts/fetch_power.py`;
see `data/README.md` for the source and licence note.
