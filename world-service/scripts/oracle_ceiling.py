"""Diagnostic: how predictable are worm events at all? Uses the HIDDEN probability field.

Lives in scripts/ on purpose: model code (ml/, planning/) may never read the hidden process.
Prints the AUC and top-5% hotspot recall of an oracle that knows today's true
event probability, as a ceiling for the Threat Oracle's metrics.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sentinel_world.config import Params  # noqa: E402
from sentinel_world.ml.train import training_schedule  # noqa: E402
from sentinel_world.sim.engine import Engine  # noqa: E402

p = Params.load()
P, Y = [], []
for seed in [int(a) for a in sys.argv[1:]] or [71, 72, 73]:
    ticks = p.model.train_ticks
    e = Engine(seed, "collect", ticks=ticks, scenario=training_schedule(seed, ticks, p), compute_pareto=False)
    snaps = []
    for _ in range(ticks):
        e.step()
        if e.tick % 4 == 0:
            s = ndimage.uniform_filter(e.hidden.last_p, 3, mode="constant") * 9
            snaps.append((e.tick, 1 - (1 - np.clip(s, 0, 1)) ** 8))
    E = np.zeros((ticks + 2, e.n, e.n), bool)
    for t, x, y in e.worm_log:
        E[t, y, x] = True
    E3 = np.stack([ndimage.maximum_filter(E[t], 3, mode="constant") for t in range(ticks + 2)])
    for t, po in snaps:
        if t + 8 <= ticks:
            P.append(po.ravel())
            Y.append(E3[t + 1:t + 9].any(0).ravel())
P, Y = np.array(P), np.array(Y)
k = int(0.05 * P.shape[1])
top = np.argpartition(-P, k, axis=1)[:, :k]
auc = float(roc_auc_score(Y.ravel(), P.ravel()))
rec = float(np.take_along_axis(Y, top, 1).sum() / Y.sum())
print(f"oracle AUC {auc:.3f}, top-5% recall {rec:.3f}, positives {int(Y.sum())}")
import json  # noqa: E402

seeds = [int(a) for a in sys.argv[1:]] or [71, 72, 73]
out = Path(__file__).resolve().parent.parent / "artifacts" / "eval" / "oracle.json"
out.write_text(json.dumps({"roc_auc": auc, "recall": rec, "positives": int(Y.sum()), "seeds": seeds,
                           "note": "oracle knows the current true event probability; ceiling for the Threat Oracle"}, indent=2))
