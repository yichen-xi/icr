from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from icr_repro.common import read_json, read_jsonl, write_json
from icr_repro.data.build_splits import build_label_buckets
from icr_repro.eval.run_eval import make_fewshot_prompt
from icr_repro.modeling.loaders import load_tokenizer


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    idx = int(round((len(values) - 1) * pct))
    return sorted(values)[idx]


def query_tail_preserved(tokenizer, prompt: str, query_prompt: str, max_length: int) -> bool:
    encoded = tokenizer(
        prompt,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_tensors=None,
    )["input_ids"]
    query_ids = tokenizer(query_prompt, add_special_tokens=False, return_tensors=None)["input_ids"]
    if not query_ids:
        return False
    tail_len = min(16, max(4, len(query_ids) // 2))
    tail = query_ids[-tail_len:]
    return encoded[-len(tail) :] == tail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--eval-file", default="outputs/icr_full/splits/eval_seed42.jsonl")
    parser.add_argument("--fewshot-pools", default="outputs/icr_full/splits/fewshot_pools.json")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--sample-per-dataset", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model_path)
    rows = read_jsonl(args.eval_file)
    pools = read_json(args.fewshot_pools)
    pool_buckets = {ds: build_label_buckets(pool, ds) for ds, pool in pools.items()}

    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        bucket = by_dataset[row["dataset"]]
        if len(bucket) < args.sample_per_dataset:
            bucket.append(row)

    report = {
        "model_path": str(args.model_path),
        "max_length": args.max_length,
        "truncation_side": tokenizer.truncation_side,
        "datasets": {},
    }
    for dataset, sample_rows in sorted(by_dataset.items()):
        zero_lengths: list[int] = []
        few_lengths: list[int] = []
        few_tail_ok = 0
        for row in sample_rows:
            zero_prompt = row["prompt"]
            few_prompt = make_fewshot_prompt(row, pools, pool_buckets, int(row.get("seed", 42)))
            zero_lengths.append(len(tokenizer(zero_prompt, add_special_tokens=True)["input_ids"]))
            few_lengths.append(len(tokenizer(few_prompt, add_special_tokens=True)["input_ids"]))
            few_tail_ok += int(query_tail_preserved(tokenizer, few_prompt, zero_prompt, args.max_length))
        report["datasets"][dataset] = {
            "samples": len(sample_rows),
            "zero_mean": mean(zero_lengths),
            "zero_max": max(zero_lengths),
            "few_mean": mean(few_lengths),
            "few_p95": _percentile(few_lengths, 0.95),
            "few_max": max(few_lengths),
            "few_over_max_length": sum(x > args.max_length for x in few_lengths),
            "few_query_tail_preserved": few_tail_ok,
        }

    if args.output:
        write_json(Path(args.output), report)
    print(report)


if __name__ == "__main__":
    main()
