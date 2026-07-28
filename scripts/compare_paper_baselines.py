from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DATASETS = [
    "agnews",
    "sst2",
    "trec",
    "csqa",
    "piqa",
    "sst5",
    "mr",
    "mrpc",
    "cb",
    "copa",
    "creak",
    "ai2scie",
]

PAPER_TABLE1 = {
    "llama2_7b": {
        "zero_shot": [67.0, 78.6, 56.6, 22.4, 52.2, 25.8, 72.2, 44.4, 37.5, 63.0, 51.8, 34.8],
        "few_shot": [81.0, 95.2, 84.6, 58.0, 59.8, 37.4, 98.6, 68.2, 41.1, 82.0, 50.8, 45.4],
        "i2cl": [85.5, 86.0, 78.6, 23.8, 55.6, 27.6, 71.6, 42.4, 38.2, 63.6, 52.6, 35.0],
        "live": [86.0, 86.2, 81.0, 24.2, 56.4, 32.8, 73.8, 47.6, 40.8, 64.8, 51.0, 34.6],
        "m2iv": [86.4, 86.4, 81.5, 24.8, 56.8, 30.8, 74.0, 46.0, 42.6, 64.8, 54.0, 35.2],
        "icr": [86.6, 86.4, 83.8, 24.8, 57.0, 38.6, 79.8, 53.4, 46.4, 68.0, 56.4, 37.2],
    },
    "qwen2_5_7b": {
        "zero_shot": [66.8, 54.0, 65.8, 80.4, 76.2, 31.4, 64.4, 72.4, 83.9, 92.0, 77.8, 90.4],
        "few_shot": [80.2, 95.6, 67.6, 82.2, 86.0, 37.2, 70.2, 76.2, 83.9, 95.0, 59.7, 95.8],
        "i2cl": [77.0, 86.4, 68.6, 81.6, 81.2, 34.6, 69.0, 70.8, 80.6, 92.6, 74.8, 91.8],
        "live": [79.0, 87.8, 70.4, 81.6, 82.0, 30.8, 68.6, 69.4, 81.0, 93.2, 72.8, 91.8],
        "m2iv": [79.6, 89.0, 70.8, 81.8, 82.5, 31.6, 71.2, 71.0, 76.0, 93.5, 74.6, 92.4],
        "icr": [80.4, 91.0, 70.6, 82.0, 82.6, 41.4, 89.4, 73.2, 84.6, 95.0, 79.2, 93.2],
    },
}

METHOD_LABELS = {
    "zero_shot": "Zero-shot",
    "few_shot": "Few-shot",
    "i2cl": "I2CL",
    "live": "LIVE",
    "m2iv": "M2IV",
    "icr": "ICR",
}

MODEL_LABELS = {
    "llama2_7b": "Llama2-7B",
    "qwen2_5_7b": "Qwen2.5-7B",
}


def collapse_count(rows: pd.DataFrame, method: str) -> int:
    pivot = rows.pivot(index="dataset", columns="method", values="accuracy")
    if method == "zero_shot" or "zero_shot" not in pivot.columns:
        return 0
    return int((pivot[method] < pivot["zero_shot"]).sum())


def paper_rows() -> pd.DataFrame:
    rows = []
    for model, methods in PAPER_TABLE1.items():
        for method, values in methods.items():
            for dataset, accuracy in zip(DATASETS, values, strict=True):
                rows.append(
                    {
                        "source": "paper_table1",
                        "model": model,
                        "method": method,
                        "dataset": dataset,
                        "accuracy": accuracy / 100.0,
                    }
                )
    return pd.DataFrame(rows)


def reproduced_rows(root: Path) -> pd.DataFrame:
    rows = []
    for model in MODEL_LABELS:
        summary_path = root / "eval" / model / "summary.csv"
        df = pd.read_csv(summary_path)
        df["source"] = "reproduced_aligned"
        df["model"] = model
        rows.append(df[["source", "model", "method", "dataset", "accuracy"]])
    return pd.concat(rows, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, model, method), group in df.groupby(["source", "model", "method"], sort=False):
        rows.append(
            {
                "source": source,
                "model": model,
                "model_label": MODEL_LABELS[model],
                "method": method,
                "method_label": METHOD_LABELS[method],
                "average": group["accuracy"].mean(),
                "collapse_count": collapse_count(df[(df["source"] == source) & (df["model"] == model)], method),
            }
        )
    return pd.DataFrame(rows)


def pct(x: float) -> str:
    return f"{x * 100:.2f}"


def write_markdown(out: Path, summary: pd.DataFrame) -> None:
    lines = [
        "# Representative Main-Table Baseline Comparison",
        "",
        "This supplement compares the local aligned reproduction against the representative training-based baselines reported in the paper main table: I2CL, LIVE, and M2IV. The upstream repository does not include executable baseline code, so those baseline rows are paper-reported reference numbers, not locally rerun results.",
        "",
        "## Overall Accuracy",
        "",
        "| Model | Source | Method | Average (%) | Collapse | Delta vs Best Paper Implicit Baseline |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for model in MODEL_LABELS:
        paper_model = summary[(summary["source"] == "paper_table1") & (summary["model"] == model)]
        best_implicit = paper_model[paper_model["method"].isin(["i2cl", "live", "m2iv"])]["average"].max()
        ordered = [
            ("paper_table1", "i2cl"),
            ("paper_table1", "live"),
            ("paper_table1", "m2iv"),
            ("paper_table1", "icr"),
            ("reproduced_aligned", "zero_shot"),
            ("reproduced_aligned", "few_shot"),
            ("reproduced_aligned", "icr"),
        ]
        for source, method in ordered:
            row = summary[(summary["source"] == source) & (summary["model"] == model) & (summary["method"] == method)]
            if row.empty:
                continue
            item = row.iloc[0]
            delta = item["average"] - best_implicit
            lines.append(
                f"| {item['model_label']} | {source} | {item['method_label']} | {pct(item['average'])} | {int(item['collapse_count'])} | {delta * 100:+.2f} |"
            )

    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            "- In the paper table, ICR is above the strongest representative implicit baseline for both Llama2-7B and Qwen2.5-7B.",
            "- In the local aligned reproduction, Qwen2.5-7B ICR remains above the best paper-reported implicit baseline. Llama2-7B ICR is slightly below paper M2IV, consistent with the already noted Llama ICR reproduction gap.",
            "- The comparison should be read as paper-reported baseline context, not as an official local rerun of I2CL/LIVE/M2IV.",
        ]
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/icr_paper_aligned")
    parser.add_argument("--output-dir", default="outputs/icr_paper_aligned/baseline_comparison")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paper = paper_rows()
    reproduced = reproduced_rows(root)
    combined = pd.concat([paper, reproduced], ignore_index=True)
    summary = summarize(combined)

    paper.to_csv(out_dir / "paper_table1_representative_baselines.csv", index=False)
    combined.to_csv(out_dir / "combined_reproduced_and_paper_table1.csv", index=False)
    summary.to_csv(out_dir / "overall_representative_baseline_comparison.csv", index=False)
    write_markdown(out_dir / "main_table_representative_baseline_comparison.md", summary)


if __name__ == "__main__":
    main()
