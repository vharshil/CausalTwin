"""
Experiment: why we correct for multiple testing (FDR).

    python scripts/fdr_experiment.py

PCMCI runs ~300 significance tests per window. At a 1% threshold, a few
tests come out "significant" by pure chance -> false causal arrows.
Benjamini-Hochberg FDR correction removes them. Expected output:
    fdr_bh  false links over 8 windows: 0
    none    false links over 8 windows: 9
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")

from causaltwin import scenario as S  # noqa: E402
from causaltwin.discovery import DiscoveryConfig, discover  # noqa: E402

sim, df, _ = S.make_data()
for fdr in ["fdr_bh", "none"]:
    cfg = DiscoveryConfig(tau_max=3, sink_vars=["failure"], known_vars=S.TIME_VARS, fdr_method=fdr)
    total, examples = 0, set()
    for lo in range(0, 7001, 1000):
        g = discover(df.iloc[lo:lo + 3000], S.ALL_VARS, cfg)
        m = S.graph_metrics(g.edge_set(), S.true_edge_set(sim, lo + 2999))
        total += len(m["spurious"])
        examples |= set(m["spurious"])
    print(f"{fdr:<7} false links over 8 windows: {total}   e.g. {sorted(examples)[:3]}")
