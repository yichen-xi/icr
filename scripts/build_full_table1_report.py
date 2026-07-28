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

MODELS = ["llama2_7b", "qwen2_5_7b"]
METHODS = ["zero_shot", "few_shot", "i2cl", "live", "m2iv", "icr"]

MODEL_LABELS = {
    "llama2_7b": "Llama2-7B",
    "qwen2_5_7b": "Qwen2.5-7B",
}

METHOD_LABELS = {
    "zero_shot": "Zero-shot",
    "few_shot": "Few-shot",
    "i2cl": "I2CL",
    "live": "LIVE",
    "m2iv": "M2IV",
    "icr": "ICR",
}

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


def pct(x: float) -> str:
    return f"{x * 100:.2f}"


def paper_long() -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for method in METHODS:
            for dataset, accuracy in zip(DATASETS, PAPER_TABLE1[model][method], strict=True):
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


def read_summary(path: Path, source: str, model: str, allowed_methods: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required summary file is missing: {path}")
    df = pd.read_csv(path)
    missing = {"method", "dataset", "accuracy"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df = df[df["method"].isin(allowed_methods)].copy()
    found = set(df["method"].unique())
    missing_methods = allowed_methods - found
    if missing_methods:
        raise ValueError(f"{path} is missing methods: {sorted(missing_methods)}")
    df["source"] = source
    df["model"] = model
    return df[["source", "model", "method", "dataset", "accuracy"]]


def local_long(root: Path) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        rows.append(
            read_summary(
                root / "eval" / model / "summary.csv",
                "local_reproduced",
                model,
                {"zero_shot", "few_shot", "icr"},
            )
        )
        rows.append(
            read_summary(
                root / "baselines" / "eval" / model / "summary.csv",
                "local_reproduced",
                model,
                {"i2cl", "live", "m2iv"},
            )
        )
    return pd.concat(rows, ignore_index=True)


def collapse_counts(df: pd.DataFrame) -> dict[tuple[str, str, str], int]:
    counts: dict[tuple[str, str, str], int] = {}
    for (source, model), group in df.groupby(["source", "model"], sort=False):
        pivot = group.pivot(index="dataset", columns="method", values="accuracy")
        for method in METHODS:
            if method == "zero_shot":
                counts[(source, model, method)] = 0
            elif method in pivot.columns and "zero_shot" in pivot.columns:
                counts[(source, model, method)] = int((pivot[method] < pivot["zero_shot"]).sum())
    return counts


def wide_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = collapse_counts(df)
    rows = []
    for source in df["source"].drop_duplicates():
        for model in MODELS:
            for method in METHODS:
                group = df[(df["source"] == source) & (df["model"] == model) & (df["method"] == method)]
                if group.empty:
                    continue
                by_dataset = dict(zip(group["dataset"], group["accuracy"], strict=True))
                row = {
                    "source": source,
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                }
                for dataset in DATASETS:
                    row[dataset] = by_dataset[dataset]
                row["average"] = sum(by_dataset[d] for d in DATASETS) / len(DATASETS)
                row["collapse_count"] = counts[(source, model, method)]
                rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(paper: pd.DataFrame, local: pd.DataFrame) -> pd.DataFrame:
    paper_wide = wide_table(paper)
    local_wide = wide_table(local)
    key_cols = ["model", "method"]
    paper_small = paper_wide[key_cols + ["average", "collapse_count"]].rename(
        columns={"average": "paper_average", "collapse_count": "paper_collapse_count"}
    )
    local_small = local_wide[key_cols + ["average", "collapse_count"]].rename(
        columns={"average": "local_average", "collapse_count": "local_collapse_count"}
    )
    out = paper_small.merge(local_small, on=key_cols, how="outer")
    out["model_label"] = out["model"].map(MODEL_LABELS)
    out["method_label"] = out["method"].map(METHOD_LABELS)
    out["delta_average"] = out["local_average"] - out["paper_average"]
    return out[
        [
            "model",
            "model_label",
            "method",
            "method_label",
            "paper_average",
            "local_average",
            "delta_average",
            "paper_collapse_count",
            "local_collapse_count",
        ]
    ]


def cell_comparison_table(paper_wide: pd.DataFrame, local_wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for method in METHODS:
            paper_row = paper_wide[(paper_wide["model"] == model) & (paper_wide["method"] == method)].iloc[0]
            local_row = local_wide[(local_wide["model"] == model) & (local_wide["method"] == method)].iloc[0]
            for dataset in DATASETS:
                paper_value = float(paper_row[dataset]) * 100
                local_value = float(local_row[dataset]) * 100
                rows.append(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "metric": dataset,
                        "metric_type": "dataset_accuracy",
                        "unit": "percentage_point",
                        "paper_value": paper_value,
                        "local_value": local_value,
                        "delta_local_minus_paper": local_value - paper_value,
                        "abs_delta": abs(local_value - paper_value),
                    }
                )
            paper_avg = float(paper_row["average"]) * 100
            local_avg = float(local_row["average"]) * 100
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "metric": "average",
                    "metric_type": "average_accuracy",
                    "unit": "percentage_point",
                    "paper_value": paper_avg,
                    "local_value": local_avg,
                    "delta_local_minus_paper": local_avg - paper_avg,
                    "abs_delta": abs(local_avg - paper_avg),
                }
            )
            paper_collapse = int(paper_row["collapse_count"])
            local_collapse = int(local_row["collapse_count"])
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "metric": "collapse_count",
                    "metric_type": "collapse_count",
                    "unit": "count",
                    "paper_value": paper_collapse,
                    "local_value": local_collapse,
                    "delta_local_minus_paper": local_collapse - paper_collapse,
                    "abs_delta": abs(local_collapse - paper_collapse),
                }
            )
    return pd.DataFrame(rows)


def delta_wide_table(cell_comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for method in METHODS:
            group = cell_comparison[(cell_comparison["model"] == model) & (cell_comparison["method"] == method)]
            row = {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "method": method,
                "method_label": METHOD_LABELS[method],
            }
            for metric in [*DATASETS, "average", "collapse_count"]:
                item = group[group["metric"] == metric].iloc[0]
                row[f"{metric}_paper"] = item["paper_value"]
                row[f"{metric}_local"] = item["local_value"]
                row[f"{metric}_delta"] = item["delta_local_minus_paper"]
            rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str], percent_cols: set[str] | None = None) -> list[str]:
    percent_cols = percent_cols or set()
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if col in percent_cols:
                cells.append(pct(float(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def comparison_cell(paper_value: float, local_value: float, unit: str) -> str:
    delta = local_value - paper_value
    if unit == "count":
        return f"{paper_value:.0f}->{local_value:.0f} ({delta:+.0f})"
    return f"{paper_value:.1f}->{local_value:.1f} ({delta:+.1f})"


def write_detailed_comparison(out: Path, cell_comparison: pd.DataFrame, comparison: pd.DataFrame) -> None:
    lines = [
        "# Table 1 Cell-by-Cell Comparison",
        "",
        "Each cell is formatted as `paper->local (delta)`. Accuracy deltas are percentage points; collapse deltas are counts. Local I2CL/LIVE/M2IV are vector-proxy implementations, not official baseline reruns.",
        "",
        "## Average And Collapse",
        "",
    ]
    summary = comparison.copy()
    summary["Model"] = summary["model_label"]
    summary["Method"] = summary["method_label"]
    summary["Paper Avg"] = summary["paper_average"]
    summary["Local Avg"] = summary["local_average"]
    summary["Delta Avg"] = summary["delta_average"]
    summary["Paper Collapse"] = summary["paper_collapse_count"]
    summary["Local Collapse"] = summary["local_collapse_count"]
    lines.extend(
        markdown_table(
            summary[["Model", "Method", "Paper Avg", "Local Avg", "Delta Avg", "Paper Collapse", "Local Collapse"]],
            ["Model", "Method", "Paper Avg", "Local Avg", "Delta Avg", "Paper Collapse", "Local Collapse"],
            {"Paper Avg", "Local Avg", "Delta Avg"},
        )
    )
    lines.extend(["", "## All Table Cells", ""])
    display_rows = []
    for model in MODELS:
        for method in METHODS:
            group = cell_comparison[(cell_comparison["model"] == model) & (cell_comparison["method"] == method)]
            row = {"Model": MODEL_LABELS[model], "Method": METHOD_LABELS[method]}
            for metric in [*DATASETS, "average", "collapse_count"]:
                item = group[group["metric"] == metric].iloc[0]
                row[metric] = comparison_cell(item["paper_value"], item["local_value"], item["unit"])
            display_rows.append(row)
    display = pd.DataFrame(display_rows)
    lines.extend(markdown_table(display, list(display.columns)))
    lines.extend(
        [
            "",
            "## Largest Absolute Accuracy Gaps",
            "",
        ]
    )
    gaps = cell_comparison[cell_comparison["unit"] == "percentage_point"].copy()
    gaps.sort_values("abs_delta", ascending=False, inplace=True)
    gaps = gaps.head(20)
    gaps["Paper"] = gaps["paper_value"].map(lambda x: f"{x:.2f}")
    gaps["Local"] = gaps["local_value"].map(lambda x: f"{x:.2f}")
    gaps["Delta"] = gaps["delta_local_minus_paper"].map(lambda x: f"{x:+.2f}")
    gaps["Abs Delta"] = gaps["abs_delta"].map(lambda x: f"{x:.2f}")
    lines.extend(
        markdown_table(
            gaps[["model_label", "method_label", "metric", "Paper", "Local", "Delta", "Abs Delta"]],
            ["model_label", "method_label", "metric", "Paper", "Local", "Delta", "Abs Delta"],
        )
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(out: Path, local_wide: pd.DataFrame, comparison: pd.DataFrame) -> None:
    lines = [
        "# Full Table 1 Reproduction",
        "",
        "This report reproduces all main Table 1 columns for the local aligned setup. Zero-shot, few-shot, and ICR are from the completed aligned reproduction. I2CL, LIVE, and M2IV are local vector-proxy reproductions because the released upstream repository does not include runnable official baseline implementations.",
        "",
        "## Average Comparison",
        "",
    ]
    comp = comparison.copy()
    comp["Model"] = comp["model_label"]
    comp["Method"] = comp["method_label"]
    comp["Paper Avg (%)"] = comp["paper_average"]
    comp["Local Avg (%)"] = comp["local_average"]
    comp["Delta (%)"] = comp["delta_average"]
    comp["Paper Collapse"] = comp["paper_collapse_count"]
    comp["Local Collapse"] = comp["local_collapse_count"]
    lines.extend(
        markdown_table(
            comp[["Model", "Method", "Paper Avg (%)", "Local Avg (%)", "Delta (%)", "Paper Collapse", "Local Collapse"]],
            ["Model", "Method", "Paper Avg (%)", "Local Avg (%)", "Delta (%)", "Paper Collapse", "Local Collapse"],
            {"Paper Avg (%)", "Local Avg (%)", "Delta (%)"},
        )
    )
    lines.extend(
        [
            "",
            "## Local Reproduced Table 1",
            "",
        ]
    )
    display = local_wide.copy()
    for col in DATASETS + ["average"]:
        display[col] = display[col].map(pct)
    display = display[["model_label", "method_label", *DATASETS, "average", "collapse_count"]]
    lines.extend(markdown_table(display, list(display.columns)))
    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- The local I2CL/LIVE/M2IV rows are executable approximations of the paper-described intervention families, not official baseline reruns.",
            "- The local full table is therefore useful for sensitivity and ranking checks, while the paper-reference rows remain the authoritative baseline numbers for exact paper comparison.",
            "- A large negative gap for local vector-proxy baselines indicates that implementation details in the official baseline methods matter substantially.",
        ]
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/icr_paper_aligned")
    parser.add_argument("--output-dir", default="outputs/icr_paper_aligned/table1_full_reproduction")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paper = paper_long()
    local = local_long(root)
    combined = pd.concat([paper, local], ignore_index=True)
    paper_wide = wide_table(paper)
    local_wide = wide_table(local)
    combined_wide = wide_table(combined)
    comparison = comparison_table(paper, local)
    cell_comparison = cell_comparison_table(paper_wide, local_wide)
    delta_wide = delta_wide_table(cell_comparison)

    paper.to_csv(out_dir / "paper_table1_long.csv", index=False)
    local.to_csv(out_dir / "local_table1_long.csv", index=False)
    combined.to_csv(out_dir / "combined_table1_long.csv", index=False)
    paper_wide.to_csv(out_dir / "paper_table1_wide.csv", index=False)
    local_wide.to_csv(out_dir / "local_table1_wide.csv", index=False)
    combined_wide.to_csv(out_dir / "combined_table1_wide.csv", index=False)
    comparison.to_csv(out_dir / "local_vs_paper_summary.csv", index=False)
    cell_comparison.to_csv(out_dir / "table1_cell_comparison_long.csv", index=False)
    delta_wide.to_csv(out_dir / "table1_delta_wide.csv", index=False)
    write_report(out_dir / "table1_full_reproduction.md", local_wide, comparison)
    write_detailed_comparison(out_dir / "table1_detailed_comparison.md", cell_comparison, comparison)

    print(f"Wrote full Table 1 report to {out_dir}")


if __name__ == "__main__":
    main()
