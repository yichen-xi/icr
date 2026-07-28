from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from icr_repro.common import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.pred_dir).rglob("predictions_rank*.jsonl")):
        rows.extend(read_jsonl(path))
    df = pd.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_seed = df.groupby(["method", "dataset", "seed"], dropna=False)["correct"].mean().reset_index()
    summary = per_seed.groupby(["method", "dataset"])["correct"].mean().reset_index()
    summary.rename(columns={"correct": "accuracy"}, inplace=True)
    summary.to_csv(out, index=False)
    overall = summary.groupby("method")["accuracy"].mean().reset_index()
    overall.to_csv(out.with_name(out.stem + "_overall.csv"), index=False)

    pivot = summary.pivot(index="dataset", columns="method", values="accuracy")
    if "zero_shot" in pivot.columns:
        collapse_rows = []
        for method in sorted(pivot.columns):
            if method == "zero_shot":
                continue
            collapsed = pivot.index[pivot[method] < pivot["zero_shot"]].tolist()
            collapse_rows.append(
                {
                    "method": method,
                    "baseline": "zero_shot",
                    "collapse_count": len(collapsed),
                    "collapsed_datasets": ";".join(collapsed),
                }
            )
        pd.DataFrame(collapse_rows).to_csv(out.with_name(out.stem + "_collapse.csv"), index=False)


if __name__ == "__main__":
    main()
