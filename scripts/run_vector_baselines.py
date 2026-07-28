from __future__ import annotations

import argparse
import contextlib
import random
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
import yaml
from tqdm import tqdm

from icr_repro.common import (
    configure_torch_determinism,
    ensure_dir,
    rank_info,
    read_json,
    read_jsonl,
    set_seed,
    shard_rows,
    write_jsonl,
)
from icr_repro.data.build_splits import balanced_sample_from_buckets, build_label_buckets
from icr_repro.modeling.loaders import load_causal_lm_full_replica, load_tokenizer
from icr_repro.modeling.token_options import score_options
from icr_repro.prompts import render_zero_shot


REP_KEYS = ("hidden", "attn", "mlp")


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def decoder_layers(model) -> list[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    raise RuntimeError("Expected a Llama/Qwen-style causal LM with model.layers.")


def make_task_fewshot_prompt(
    row: dict,
    pools: dict[str, list[dict]],
    pool_buckets: dict[str, dict[str, list[dict]]],
    seed: int,
    shots_per_label: int,
) -> str:
    dataset = row["dataset"]
    rng = random.Random(f"baseline:{seed}:{row['id']}")
    demos = balanced_sample_from_buckets(pool_buckets[dataset], shots_per_label, rng, row.get("query_id"))
    return "\n\n".join([f"{render_zero_shot(dataset, demo).prompt} {render_zero_shot(dataset, demo).answer}" for demo in demos] + [row["prompt"]])


class BranchCapture:
    def __init__(self, model) -> None:
        self.attn: dict[int, torch.Tensor] = {}
        self.mlp: dict[int, torch.Tensor] = {}
        self._handles = []
        for idx, layer in enumerate(decoder_layers(model)):
            self._handles.append(layer.self_attn.register_forward_hook(self._capture("attn", idx)))
            self._handles.append(layer.mlp.register_forward_hook(self._capture("mlp", idx)))

    def _capture(self, name: str, idx: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            store = self.attn if name == "attn" else self.mlp
            store[idx] = tensor[:, -1, :].detach().float().cpu()
            return output

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def collect_representations(model, tokenizer, prompt: str, max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    capture = BranchCapture(model)
    try:
        batch = tokenizer([prompt], padding=False, truncation=True, max_length=max_length, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            out = model(**batch, output_hidden_states=True, use_cache=False)
        hidden = torch.stack([state[:, -1, :].detach().float().cpu().squeeze(0) for state in out.hidden_states[1:]], dim=0)
        attn = torch.stack([capture.attn[i].squeeze(0) for i in range(len(capture.attn))], dim=0)
        mlp = torch.stack([capture.mlp[i].squeeze(0) for i in range(len(capture.mlp))], dim=0)
        return {"hidden": hidden, "attn": attn, "mlp": mlp}
    finally:
        capture.close()


def empty_sums(datasets: list[str], n_layers: int, hidden_size: int) -> dict:
    return {
        dataset: {
            "count": 0,
            "hidden": torch.zeros(n_layers, hidden_size, dtype=torch.float32),
            "attn": torch.zeros(n_layers, hidden_size, dtype=torch.float32),
            "mlp": torch.zeros(n_layers, hidden_size, dtype=torch.float32),
        }
        for dataset in datasets
    }


def add_delta(sums: dict, dataset: str, delta: dict[str, torch.Tensor]) -> None:
    sums[dataset]["count"] += 1
    for key in REP_KEYS:
        sums[dataset][key] += delta[key]


def save_partial(path: Path, sums: dict, cfg: dict, rank: int, world_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"rank": rank, "world_size": world_size, "config": cfg, "sums": sums}, path)


def aggregate_partials(partial_dir: Path, output: Path, world_size: int) -> None:
    partials = [torch.load(partial_dir / f"vectors_partial_rank{rank:02d}.pt", map_location="cpu", weights_only=False) for rank in range(world_size)]
    datasets = list(partials[0]["sums"])
    first = partials[0]["sums"][datasets[0]]
    n_layers, hidden_size = first["hidden"].shape
    merged = empty_sums(datasets, n_layers, hidden_size)
    for part in partials:
        for dataset in datasets:
            merged[dataset]["count"] += int(part["sums"][dataset]["count"])
            for key in REP_KEYS:
                merged[dataset][key] += part["sums"][dataset][key]

    vectors: dict[str, dict[str, torch.Tensor | int]] = {}
    for dataset in datasets:
        count = max(int(merged[dataset]["count"]), 1)
        vectors[dataset] = {"count": count}
        for key in REP_KEYS:
            vectors[dataset][key] = (merged[dataset][key] / count).to(dtype=torch.float16)

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vectors": vectors, "metadata": {"world_size": world_size}}, output)


def extract(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    configure_torch_determinism()
    set_seed(int(cfg.get("seed", 42)))
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tokenizer = load_tokenizer(cfg["model_path"])
    model = load_causal_lm_full_replica(cfg["model_path"], device)
    layers = decoder_layers(model)
    n_layers = len(layers)
    hidden_size = int(getattr(model.config, "hidden_size"))
    max_length = int(args.max_length or cfg.get("max_length", 2048))

    rows_all = read_jsonl(args.train_file)
    rows = shard_rows(rows_all, rank, world_size)
    pools = read_json(args.pools_file)
    pool_buckets = {dataset: build_label_buckets(pool, dataset) for dataset, pool in pools.items()}
    datasets = sorted(pools)
    sums = empty_sums(datasets, n_layers, hidden_size)

    for row in tqdm(rows, disable=rank != 0):
        few_prompt = make_task_fewshot_prompt(row, pools, pool_buckets, int(cfg.get("seed", 42)), args.shots_per_label)
        zero_rep = collect_representations(model, tokenizer, row["prompt"], max_length, device)
        few_rep = collect_representations(model, tokenizer, few_prompt, max_length, device)
        delta = {key: few_rep[key] - zero_rep[key] for key in REP_KEYS}
        add_delta(sums, row["dataset"], delta)

    partial_dir = ensure_dir(Path(args.output).parent / f"{Path(args.output).stem}_partials")
    save_partial(partial_dir / f"vectors_partial_rank{rank:02d}.pt", sums, cfg, rank, world_size)
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
    if rank == 0:
        aggregate_partials(partial_dir, Path(args.output), world_size)
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


@contextlib.contextmanager
def layer_output_injection(model, vectors: torch.Tensor, scale: float) -> Iterator[None]:
    layers = decoder_layers(model)
    device_vectors = [vectors[i].to(device=next(layers[i].parameters()).device) for i in range(len(layers))]
    handles = []

    for idx, layer in enumerate(layers):
        vec = device_vectors[idx]

        def hook(_module, _inputs, output, vec=vec):
            hidden = output[0] if isinstance(output, tuple) else output
            injected = hidden.clone()
            injected[:, -1, :] = injected[:, -1, :] + vec.to(dtype=hidden.dtype) * scale
            if isinstance(output, tuple):
                return (injected,) + output[1:]
            return injected

        handles.append(layer.register_forward_hook(hook))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextlib.contextmanager
def branch_output_injection(
    model,
    attn_vectors: torch.Tensor | None,
    mlp_vectors: torch.Tensor | None,
    attn_scale: float,
    mlp_scale: float,
) -> Iterator[None]:
    layers = decoder_layers(model)
    handles = []
    for idx, layer in enumerate(layers):
        if attn_vectors is not None:
            vec = attn_vectors[idx].to(device=next(layer.self_attn.parameters()).device)

            def attn_hook(_module, _inputs, output, vec=vec):
                hidden = output[0] if isinstance(output, tuple) else output
                injected = hidden.clone()
                injected[:, -1, :] = injected[:, -1, :] + vec.to(dtype=hidden.dtype) * attn_scale
                if isinstance(output, tuple):
                    return (injected,) + output[1:]
                return injected

            handles.append(layer.self_attn.register_forward_hook(attn_hook))
        if mlp_vectors is not None:
            vec = mlp_vectors[idx].to(device=next(layer.mlp.parameters()).device)

            def mlp_hook(_module, _inputs, output, vec=vec):
                injected = output.clone()
                injected[:, -1, :] = injected[:, -1, :] + vec.to(dtype=output.dtype) * mlp_scale
                return injected

            handles.append(layer.mlp.register_forward_hook(mlp_hook))

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def eval_baselines(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    configure_torch_determinism()
    set_seed(int(cfg.get("seed", 42)))
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tokenizer = load_tokenizer(cfg["model_path"])
    model = load_causal_lm_full_replica(cfg["model_path"], device)
    max_length = int(args.max_length or cfg.get("max_length", 2048))
    rows = shard_rows(read_jsonl(args.eval_file), rank, world_size)
    output = ensure_dir(args.output)

    vector_obj = torch.load(args.vectors, map_location="cpu", weights_only=False)
    vectors = vector_obj["vectors"]
    preds: list[dict] = []
    method_set = set(args.methods)

    for row in tqdm(rows, disable=rank != 0):
        dataset_vectors = vectors[row["dataset"]]
        for method in args.methods:
            if method == "i2cl":
                with layer_output_injection(model, dataset_vectors["hidden"], args.i2cl_scale):
                    option_scores = score_options(model, tokenizer, row["prompt"], list(row["options"]), max_length, device)
            elif method == "live":
                with branch_output_injection(model, dataset_vectors["attn"], None, args.live_scale, 0.0):
                    option_scores = score_options(model, tokenizer, row["prompt"], list(row["options"]), max_length, device)
            elif method == "m2iv":
                with branch_output_injection(
                    model,
                    dataset_vectors["attn"],
                    dataset_vectors["mlp"],
                    args.m2iv_attn_scale,
                    args.m2iv_mlp_scale,
                ):
                    option_scores = score_options(model, tokenizer, row["prompt"], list(row["options"]), max_length, device)
            else:
                raise KeyError(method)

            scores = option_scores.float().cpu().tolist()
            pred = row["options"][int(torch.tensor(scores).argmax().item())]
            preds.append(
                {
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "seed": row.get("seed"),
                    "method": method,
                    "baseline_variant": "local_vector_proxy",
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


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract")
    extract_parser.add_argument("--config", required=True)
    extract_parser.add_argument("--train-file", required=True)
    extract_parser.add_argument("--pools-file", required=True)
    extract_parser.add_argument("--output", required=True)
    extract_parser.add_argument("--max-length", type=int)
    extract_parser.add_argument("--shots-per-label", type=int, default=5)

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--eval-file", required=True)
    eval_parser.add_argument("--pools-file", required=True)
    eval_parser.add_argument("--vectors", required=True)
    eval_parser.add_argument("--output", required=True)
    eval_parser.add_argument("--methods", nargs="+", default=["i2cl", "live", "m2iv"])
    eval_parser.add_argument("--max-length", type=int)
    eval_parser.add_argument("--i2cl-scale", type=float, default=1.0)
    eval_parser.add_argument("--live-scale", type=float, default=1.0)
    eval_parser.add_argument("--m2iv-attn-scale", type=float, default=0.5)
    eval_parser.add_argument("--m2iv-mlp-scale", type=float, default=0.5)

    args = parser.parse_args()
    if args.command == "extract":
        extract(args)
    elif args.command == "eval":
        eval_baselines(args)
    else:
        raise KeyError(args.command)


if __name__ == "__main__":
    main()
