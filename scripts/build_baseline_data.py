from __future__ import annotations

import argparse
import random

from icr_repro.common import ensure_dir, set_seed, write_json, write_jsonl
from icr_repro.data.build_splits import build_label_buckets, load_all, sample_rows
from icr_repro.data.catalog import ALL_DATASETS
from icr_repro.prompts import render_zero_shot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/icr_full/splits")
    parser.add_argument("--cache-dir", default=".cache/huggingface/datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument("--train-count", type=int, default=500)
    args = parser.parse_args()

    set_seed(args.seed)
    out = ensure_dir(args.output_dir)
    train, _, _ = load_all(args.cache_dir)
    rng = random.Random(args.seed)

    pools: dict[str, list[dict]] = {}
    train_rows: list[dict] = []
    for dataset in ALL_DATASETS:
        pool = sample_rows(train[dataset], min(len(train[dataset]), args.pool_size), rng)
        pools[dataset] = pool
        for row in sample_rows(train[dataset], min(len(train[dataset]), args.train_count), rng):
            rendered = render_zero_shot(dataset, row)
            train_rows.append(
                {
                    "id": f"baseline_train:{dataset}:{row['_id']}",
                    "dataset": dataset,
                    "query_id": row["_id"],
                    "raw": row,
                    "prompt": rendered.prompt,
                    "answer": rendered.answer,
                    "options": rendered.options,
                }
            )

    manifest = {
        "seed": args.seed,
        "pool_size": args.pool_size,
        "train_count_per_dataset": args.train_count,
        "datasets": ALL_DATASETS,
        "label_counts": {dataset: {k: len(v) for k, v in build_label_buckets(pools[dataset], dataset).items()} for dataset in ALL_DATASETS},
    }
    write_json(out / "baseline_fewshot_pools.json", pools)
    write_jsonl(out / "baseline_vector_train.jsonl", train_rows)
    write_json(out / "baseline_data_manifest.json", manifest)


if __name__ == "__main__":
    main()
