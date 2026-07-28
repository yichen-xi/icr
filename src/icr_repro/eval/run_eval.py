from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from icr_repro.common import configure_torch_determinism, ensure_dir, rank_info, read_json, read_jsonl, set_seed, shard_rows, write_jsonl
from icr_repro.data.build_splits import balanced_sample_from_buckets, build_label_buckets
from icr_repro.data.catalog import ID_DATASETS
from icr_repro.modeling.icr_attention import ICRContext, attach_parent_pointers, patch_attention, set_icr_context
from icr_repro.modeling.loaders import infer_model_dims, load_causal_lm_full_replica, load_tokenizer
from icr_repro.modeling.token_options import score_options
from icr_repro.pids.io import load_pids
from icr_repro.prompts import render_zero_shot
from icr_repro.router.model import ICRRouter, active_late_layers


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tokenize(tokenizer, prompt: str, max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = tokenizer([prompt], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def encode_one(encoder: SentenceTransformer, prompt: str, device: torch.device) -> torch.Tensor:
    arr = encoder.encode([prompt], batch_size=1, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
    return torch.tensor(arr, dtype=torch.float32, device=device)


def make_fewshot_prompt(
    row: dict,
    pools: dict[str, list[dict]],
    pool_buckets: dict[str, dict[str, list[dict]]],
    seed: int,
    id_shots_per_label: int = 5,
    ood_shots_per_id_dataset: int = 3,
) -> str:
    rng = random.Random(f"{seed}:{row['id']}")
    demos: list[tuple[str, dict]] = []
    if row["dataset"] in ID_DATASETS:
        for demo in balanced_sample_from_buckets(pool_buckets[row["dataset"]], id_shots_per_label, rng):
            demos.append((row["dataset"], demo))
    else:
        for ds in ID_DATASETS:
            pool = pools[ds]
            demos.extend((ds, x) for x in rng.sample(pool, min(ood_shots_per_id_dataset, len(pool))))
        rng.shuffle(demos)
    return "\n\n".join(
        [f"{render_zero_shot(ds, demo).prompt} {render_zero_shot(ds, demo).answer}" for ds, demo in demos]
        + [row["prompt"]]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--methods", nargs="+", default=["zero_shot", "few_shot", "icr"])
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    configure_torch_determinism()
    set_seed(int(cfg.get("seed", 42)))
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rows = shard_rows(read_jsonl(args.eval_file), rank, world_size)
    output = ensure_dir(args.output)
    tokenizer = load_tokenizer(cfg["model_path"])
    model = load_causal_lm_full_replica(cfg["model_path"], device)
    model.eval()
    attach_parent_pointers(model)
    patch_attention(model)
    dims = infer_model_dims(model)
    active_layers = active_late_layers(dims["layers"])

    router = None
    encoder = None
    uq = uk = None
    if "icr" in args.methods:
        uq, uk = load_pids(cfg["pids_path"], active_layers, device=device)
        router = ICRRouter(
            encoder_dim=int(cfg.get("encoder_dim", 384)),
            num_layers=len(active_layers),
            num_heads=dims["heads"],
            rank=int(cfg.get("rank", 8)),
            hidden_dim=int(cfg.get("router_hidden_dim", 1024)),
        ).to(device)
        router.load_state_dict(torch.load(cfg["router_path"], map_location=device, weights_only=True))
        router.eval()
        encoder = SentenceTransformer(cfg.get("encoder_name", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu")

    pools = read_json(cfg["fewshot_pools"]) if "few_shot" in args.methods else {}
    pool_buckets = {ds: build_label_buckets(pool, ds) for ds, pool in pools.items()} if "few_shot" in args.methods else {}
    max_length = int(cfg.get("max_length", 2048))
    id_shots_per_label = int(cfg.get("fewshot_id_shots_per_label", 5))
    ood_shots_per_id_dataset = int(cfg.get("fewshot_ood_shots_per_id_dataset", 3))
    preds: list[dict] = []

    for row in tqdm(rows, disable=rank != 0):
        for method in args.methods:
            if method == "zero_shot":
                prompt = row["prompt"]
                set_icr_context(model, None)
            elif method == "few_shot":
                prompt = make_fewshot_prompt(
                    row,
                    pools,
                    pool_buckets,
                    int(row.get("seed", 42)),
                    id_shots_per_label=id_shots_per_label,
                    ood_shots_per_id_dataset=ood_shots_per_id_dataset,
                )
                set_icr_context(model, None)
            elif method == "icr":
                prompt = row["prompt"]
                assert router is not None and encoder is not None and uq is not None and uk is not None
                with torch.no_grad():
                    emb = encode_one(encoder, prompt, device)
                    alpha, gamma = router(emb)
                set_icr_context(model, ICRContext(active_layers, uq, uk, alpha, gamma, routing_scale=0.8))
            else:
                raise KeyError(method)

            with torch.no_grad():
                option_scores = score_options(model, tokenizer, prompt, list(row["options"]), max_length, device)
            set_icr_context(model, None)
            scores = option_scores.float().cpu().tolist()
            pred = row["options"][int(torch.tensor(scores).argmax().item())]
            preds.append(
                {
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "seed": row.get("seed"),
                    "method": method,
                    "answer": row["answer"],
                    "prediction": pred,
                    "correct": pred == row["answer"],
                    "scores": dict(zip(row["options"], scores, strict=False)),
                }
            )

    write_jsonl(output / f"predictions_rank{rank:02d}.jsonl", preds)
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
