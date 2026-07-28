from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm

from icr_repro.common import configure_torch_determinism, ensure_dir, rank_info, read_jsonl, set_seed, shard_rows
from icr_repro.modeling.icr_attention import CaptureStore, attach_parent_pointers, patch_attention, set_capture_store
from icr_repro.modeling.loaders import infer_model_dims, load_causal_lm_full_replica, load_tokenizer


def collate_prompts(tokenizer, prompts: list[str], max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    batch = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompts", default="outputs/icr_full/splits/pid_prompts.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_torch_determinism()
    set_seed(args.seed)
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rows = shard_rows(read_jsonl(args.prompts), rank, world_size)
    output = ensure_dir(args.output)
    tokenizer = load_tokenizer(args.model_path)
    model = load_causal_lm_full_replica(args.model_path, device)
    attach_parent_pointers(model)
    dims = infer_model_dims(model)

    store = CaptureStore.create()
    patch_attention(model, store)

    for start in tqdm(range(0, len(rows), args.batch_size), disable=rank != 0):
        batch = rows[start : start + args.batch_size]
        inputs = collate_prompts(tokenizer, [x["prompt"] for x in batch], args.max_length, device)
        with torch.no_grad():
            model(**inputs, use_cache=False)

    for layer in range(dims["layers"]):
        q = torch.cat(store.q.get(layer, []), dim=0) if layer in store.q else torch.empty(0, dims["hidden"], dtype=torch.float16)
        k = torch.cat(store.k.get(layer, []), dim=0) if layer in store.k else torch.empty(0, dims["hidden"], dtype=torch.float16)
        torch.save({"q": q, "k": k}, output / f"rank{rank:02d}_layer{layer:02d}.pt")

    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
