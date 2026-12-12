"""Feature-group ablation for LightGBM on PEMS08.

"no_speed_occ" leaves only flow-derived inputs (plus calendar), which is the
same information the graph-network papers use, so that row is the fairer one
to compare with their numbers.

    python -m experiments.run_ablation
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.run_offline import design
from trafficstream.data import load_pems
from trafficstream.features import FEATURE_NAMES, Profile, make_features, targets
from trafficstream.metrics import report
from trafficstream.models import GBMForecaster

GROUPS = {
    "speed_occ": [n for n in FEATURE_NAMES if n.startswith(("speed_", "occ_", "up_speed", "down_speed"))],
    "graph": [n for n in FEATURE_NAMES if n.startswith(("up_", "down_"))],
    "profile": ["profile_target", "profile_now", "dev_from_profile"],
    "calendar": ["tod_sin", "tod_cos", "dow", "weekend"],
}
VARIANTS = {
    "full": [],
    "no_speed_occ": GROUPS["speed_occ"],
    "no_graph": GROUPS["graph"],
    "no_profile": GROUPS["profile"],
    "no_profile_no_calendar": GROUPS["profile"] + GROUPS["calendar"],
}


def main(name="PEMS08", horizons=(3, 12), max_rows=600_000):
    rng = np.random.default_rng(42)
    d = load_pems(name)
    tr, va, te = d.splits["train"], d.splits["val"], d.splits["test"]
    prof = Profile(d.timestamps[0].dayofweek).fit(d.flow[slice(*tr)], d.missing[slice(*tr)])
    test_origins = np.arange(te[0], te[1] - 12)
    rows = []
    for h in horizons:
        Xtr, ytr, mtr = design(d, prof, *tr, h, max_rows, rng)
        Xva, yva, mva = design(d, prof, *va, h, 200_000, rng)
        Xte = make_features(d.values, test_origins, test_origins, h, prof, d.adj_in, d.adj_out)
        yte, mte = targets(d.flow, d.missing, test_origins, h)
        for variant, drop in VARIANTS.items():
            keep = [i for i, n in enumerate(FEATURE_NAMES) if n not in drop]
            m = GBMForecaster().fit(Xtr[:, keep], ytr, mtr, Xva[:, keep], yva, mva)
            r = report(yte, m.predict(Xte[:, keep]), mte)
            label = "no_speed_occ (flow only)" if variant == "no_speed_occ" else variant
            rows.append({"variant": label, "horizon": h, "n_features": len(keep), **r})
            print(f"h={h:2d} {label:26s} MAE {r['MAE']:.2f}")
    df = pd.DataFrame(rows).round(3)
    df.to_csv(f"results/ablation_{name}.csv", index=False)
    print(df.pivot(index="variant", columns="horizon", values="MAE"))


if __name__ == "__main__":
    main()
