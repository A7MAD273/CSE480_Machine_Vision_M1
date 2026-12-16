"""Run the whole Milestone 1 pipeline, or selected stages.

    python -m src.milestone1.main                 # every stage in order
    python -m src.milestone1.main --from 8        # stages 8.. (re-uses cached features)
    python -m src.milestone1.main --only 12 13    # cost analysis + figures

Stage numbers follow the project plan:
 0 dataset+splits | 1 preprocessing study | 2 handcrafted | 3 transformer | 4 BoVW
 5 ALL matrix + 6 dictionary | 7 mRMR | 8-10 standardisation + 1-NN + K-NN grid
 11 mRMR evaluation | 12 cost | 13 figures | 14 docs + dashboard + report
"""
import argparse
import importlib
import time


def _call(module, fn="run"):
    return lambda: getattr(importlib.import_module(module), fn)()


STAGES = [
    (0, "dataset + splits", _call("src.milestone1.stages.stage0_data")),
    (1, "preprocessing study (Table 1.1)", _call("src.milestone1.stages.stage1_preprocessing")),
    (2, "handcrafted descriptors", _call("src.milestone1.stages.stage2_handcrafted")),
    (3, "frozen Swin-T backbone", _call("src.milestone1.stages.stage3_transformer")),
    (4, "bag of visual words", _call("src.milestone1.stages.stage4_bovw")),
    (5, "ALL matrix + feature dictionary (stages 5-6)", _call("src.milestone1.stages.stage5_6_matrices")),
    (7, "mRMR selection", _call("src.milestone1.stages.stage7_mrmr")),
    (8, "standardisation, 1-NN, K-NN grid (stages 8-10, Tables 1.2-1.3)", _call("src.milestone1.stages.stage8_10_classification")),
    (11, "mRMR evaluation (Table 1.4)", _call("src.milestone1.stages.stage11_mrmr_eval")),
    (12, "cost analysis (Table 1.5)", _call("src.milestone1.analysis.cost_analysis")),
    (13, "figures", _call("src.milestone1.reporting.visualization", "run_all")),
    (14, "docs, dashboard, report", _call("src.milestone1.reporting.build_outputs")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--only", type=int, nargs="*")
    a = ap.parse_args()
    for n, name, fn in STAGES:
        if (a.only and n not in a.only) or (not a.only and n < a.start):
            continue
        t = time.time()
        print(f"\n===== stage {n}: {name} =====")
        fn()
        print(f"===== stage {n} done in {time.time() - t:.1f} s =====")


if __name__ == "__main__":
    main()
