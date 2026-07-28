from __future__ import annotations

import argparse
import contextlib
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from icr_repro.common import (
    configure_torch_determinism,
    ensure_dir,
    rank_info,
    read_json,
    read_jsonl,
    set_seed,
    write_json,
    write_jsonl,
)
from icr_repro.data.build_splits import balanced_sample_from_buckets, build_label_buckets
from icr_repro.data.catalog import ALL_DATASETS
from icr_repro.modeling.loaders import load_causal_lm_full_replica, load_tokenizer
from icr_repro.modeling.token_options import score_options
from icr_repro.prompts import render_zero_shot


I2CL_MODULES = ("mlp", "attn")
TRAINABLE_METHODS = ("i2cl", "live", "m2iv")


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def decoder_layers(model) -> list[torch.nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    raise RuntimeError("Expected a Llama/Qwen-style causal LM with model.layers.")


def canonicalize_train_row(row: dict) -> dict:
    row = dict(row)
    if "raw" in row:
        rendered = render_zero_shot(row["dataset"], row["raw"])
        row["prompt"] = rendered.prompt
        row["answer"] = rendered.answer
        row["options"] = rendered.options
    return normalize_scoring_row(row)


def normalize_scoring_row(row: dict) -> dict:
    row = dict(row)
    answer = str(row["answer"])
    options = [str(x) for x in row["options"]]
    if row["dataset"] == "ai2scie" and answer not in options and answer.isdigit():
        row["options"] = [str(i + 1) for i in range(len(options))]
    else:
        row["options"] = options
    row["answer"] = answer
    return row


def valid_row(row: dict) -> bool:
    return row["answer"] in row["options"]


class BranchCapture:
    def __init__(self, model) -> None:
        self.attn: dict[int, torch.Tensor] = {}
        self.mlp: dict[int, torch.Tensor] = {}
        self.handles = []
        for idx, layer in enumerate(decoder_layers(model)):
            self.handles.append(layer.self_attn.register_forward_hook(self._capture("attn", idx)))
            self.handles.append(layer.mlp.register_forward_hook(self._capture("mlp", idx)))

    def _capture(self, name: str, idx: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            store = self.attn if name == "attn" else self.mlp
            store[idx] = tensor[:, -1, :].detach().float()
            return output

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def collect_branch_reps(model, tokenizer, prompt: str, max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    capture = BranchCapture(model)
    try:
        batch = tokenizer([prompt], padding=False, truncation=True, max_length=max_length, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            _ = model(**batch, use_cache=False)
        n_layers = len(decoder_layers(model))
        attn = torch.stack([capture.attn[i].squeeze(0) for i in range(n_layers)], dim=0)
        mlp = torch.stack([capture.mlp[i].squeeze(0) for i in range(n_layers)], dim=0)
        return {"attn": attn, "mlp": mlp}
    finally:
        capture.close()


def context_demo_items(pools: dict[str, list[dict]], seed: int, shots_per_label: int) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for dataset in ALL_DATASETS:
        if dataset not in pools:
            continue
        rng = random.Random(f"trainable-context:{seed}:{dataset}")
        buckets = build_label_buckets(pools[dataset], dataset)
        demos = balanced_sample_from_buckets(buckets, shots_per_label, rng)
        for demo in demos:
            rendered = render_zero_shot(dataset, demo)
            items.append((dataset, f"{rendered.prompt} {rendered.answer}"))
    return items


def extract_contexts(args: argparse.Namespace) -> None:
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
    n_layers = len(decoder_layers(model))
    hidden_size = int(model.config.hidden_size)
    max_length = int(args.max_length or cfg.get("max_length", 2048))

    pools = read_json(args.pools_file)
    datasets = [dataset for dataset in ALL_DATASETS if dataset in pools]
    dataset_to_idx = {dataset: idx for idx, dataset in enumerate(datasets)}
    items = context_demo_items(pools, int(cfg.get("seed", 42)), args.shots_per_label)
    local_items = items[rank::world_size]

    sums = {
        "attn": torch.zeros(len(datasets), n_layers, hidden_size, dtype=torch.float32, device=device),
        "mlp": torch.zeros(len(datasets), n_layers, hidden_size, dtype=torch.float32, device=device),
    }
    counts = torch.zeros(len(datasets), dtype=torch.float32, device=device)

    for dataset, prompt in tqdm(local_items, disable=rank != 0):
        reps = collect_branch_reps(model, tokenizer, prompt, max_length, device)
        idx = dataset_to_idx[dataset]
        sums["attn"][idx] += reps["attn"].to(device)
        sums["mlp"][idx] += reps["mlp"].to(device)
        counts[idx] += 1.0

    if world_size > 1:
        for tensor in sums.values():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    if rank == 0:
        vectors: dict[str, dict[str, torch.Tensor | int]] = {}
        for dataset in datasets:
            idx = dataset_to_idx[dataset]
            denom = max(float(counts[idx].item()), 1.0)
            vectors[dataset] = {
                "count": int(counts[idx].item()),
                "attn": (sums["attn"][idx] / denom).cpu().to(torch.float16),
                "mlp": (sums["mlp"][idx] / denom).cpu().to(torch.float16),
            }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "vectors": vectors,
                "metadata": {
                    "variant": "split_demo_context_mean",
                    "source": "I2CL official-style split demonstration context vectors",
                    "shots_per_label": args.shots_per_label,
                    "world_size": world_size,
                },
            },
            output,
        )
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


class TrainableBaselineAdapter(torch.nn.Module):
    def __init__(self, method: str, context: dict[str, torch.Tensor], device: torch.device) -> None:
        super().__init__()
        if method not in TRAINABLE_METHODS:
            raise KeyError(method)
        self.method = method
        attn = context["attn"].float().to(device)
        mlp = context["mlp"].float().to(device)
        self.register_buffer("attn_context", attn)
        self.register_buffer("mlp_context", mlp)
        n_layers = attn.shape[0]
        if method == "i2cl":
            init = torch.tensor([0.1, 1.0], dtype=torch.float32, device=device)
            self.linear_coef = torch.nn.Parameter(init.repeat(n_layers, len(I2CL_MODULES), 1))
        elif method == "live":
            self.attn_vectors = torch.nn.Parameter(attn.clone())
            self.attn_coef = torch.nn.Parameter(torch.full((n_layers,), 0.1, dtype=torch.float32, device=device))
        elif method == "m2iv":
            self.attn_vectors = torch.nn.Parameter(attn.clone())
            self.mlp_vectors = torch.nn.Parameter(mlp.clone())
            self.attn_coef = torch.nn.Parameter(torch.full((n_layers,), 0.05, dtype=torch.float32, device=device))
            self.mlp_coef = torch.nn.Parameter(torch.full((n_layers,), 0.05, dtype=torch.float32, device=device))

    def regularization(self) -> torch.Tensor:
        reg = torch.zeros((), dtype=torch.float32, device=self.attn_context.device)
        if self.method == "i2cl":
            reg = reg + (self.linear_coef[..., 0] ** 2).mean()
            reg = reg + ((self.linear_coef[..., 1] - 1.0) ** 2).mean()
        elif self.method == "live":
            reg = reg + (self.attn_vectors.float().norm(dim=-1) ** 2).mean() * 1e-4
            reg = reg + (self.attn_coef**2).mean()
        elif self.method == "m2iv":
            reg = reg + (self.attn_vectors.float().norm(dim=-1) ** 2).mean() * 1e-4
            reg = reg + (self.mlp_vectors.float().norm(dim=-1) ** 2).mean() * 1e-4
            reg = reg + (self.attn_coef**2).mean() + (self.mlp_coef**2).mean()
        return reg


@contextlib.contextmanager
def apply_adapter(model, adapter: TrainableBaselineAdapter, train_mode: bool, noise_scale: float = 0.0) -> Iterator[None]:
    layers = decoder_layers(model)
    handles = []

    def expand_vector(vec: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return vec.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1).expand(hidden.size(0), hidden.size(1), -1)

    try:
        if adapter.method == "i2cl":
            module_to_idx = {module: idx for idx, module in enumerate(I2CL_MODULES)}
            for layer_idx, layer in enumerate(layers):
                for module_name in I2CL_MODULES:
                    module = layer.mlp if module_name == "mlp" else layer.self_attn
                    context = adapter.mlp_context[layer_idx] if module_name == "mlp" else adapter.attn_context[layer_idx]
                    coef = adapter.linear_coef[layer_idx, module_to_idx[module_name]]

                    def hook(_module, _inputs, output, context=context, coef=coef):
                        hidden = output[0] if isinstance(output, tuple) else output
                        injected = coef[1].to(dtype=hidden.dtype) * hidden + coef[0].to(dtype=hidden.dtype) * expand_vector(
                            context, hidden
                        )
                        if train_mode and noise_scale > 0:
                            output_norm = injected.detach().norm(p=2, dim=-1, keepdim=True)
                            injected = injected + torch.randn_like(injected) * output_norm * noise_scale
                        if isinstance(output, tuple):
                            return (injected,) + output[1:]
                        return injected

                    handles.append(module.register_forward_hook(hook))
        else:
            for layer_idx, layer in enumerate(layers):
                if adapter.method in {"live", "m2iv"}:
                    attn_vec = adapter.attn_vectors[layer_idx]
                    attn_coef = adapter.attn_coef[layer_idx]

                    def attn_hook(_module, _inputs, output, vec=attn_vec, coef=attn_coef):
                        hidden = output[0] if isinstance(output, tuple) else output
                        injected = hidden + coef.to(dtype=hidden.dtype) * expand_vector(vec, hidden)
                        if isinstance(output, tuple):
                            return (injected,) + output[1:]
                        return injected

                    handles.append(layer.self_attn.register_forward_hook(attn_hook))
                if adapter.method == "m2iv":
                    mlp_vec = adapter.mlp_vectors[layer_idx]
                    mlp_coef = adapter.mlp_coef[layer_idx]

                    def mlp_hook(_module, _inputs, output, vec=mlp_vec, coef=mlp_coef):
                        return output + coef.to(dtype=output.dtype) * expand_vector(vec, output)

                    handles.append(layer.mlp.register_forward_hook(mlp_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def make_task_fewshot_prompt(
    row: dict,
    pools: dict[str, list[dict]],
    pool_buckets: dict[str, dict[str, list[dict]]],
    seed: int,
    shots_per_label: int,
) -> str:
    dataset = row["dataset"]
    rng = random.Random(f"trainable-baseline:{seed}:{row['id']}")
    demos = balanced_sample_from_buckets(pool_buckets[dataset], shots_per_label, rng, row.get("query_id"))
    rendered_demos = [render_zero_shot(dataset, demo) for demo in demos]
    return "\n\n".join([f"{demo.prompt} {demo.answer}" for demo in rendered_demos] + [row["prompt"]])


def load_grouped_train_rows(path: str | Path, limit_per_dataset: int, seed: int) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(path):
        row = canonicalize_train_row(row)
        if valid_row(row):
            grouped[row["dataset"]].append(row)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {}
    for dataset in ALL_DATASETS:
        rows = list(grouped.get(dataset, []))
        rng.shuffle(rows)
        if limit_per_dataset > 0:
            rows = rows[:limit_per_dataset]
        out[dataset] = rows
    return out


def reduce_trainable_grads(adapter: TrainableBaselineAdapter, world_size: int) -> None:
    if world_size <= 1:
        return
    for param in adapter.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)


def option_loss(scores: torch.Tensor, row: dict) -> torch.Tensor:
    target = torch.tensor([row["options"].index(row["answer"])], dtype=torch.long, device=scores.device)
    return F.cross_entropy(scores.unsqueeze(0), target)


def distill_loss(student_scores: torch.Tensor, teacher_scores: torch.Tensor, temperature: float) -> torch.Tensor:
    t = max(float(temperature), 1e-6)
    return F.kl_div(
        F.log_softmax(student_scores / t, dim=-1),
        F.softmax(teacher_scores.to(student_scores.device) / t, dim=-1),
        reduction="batchmean",
    ) * (t * t)


def train_one_dataset(
    model,
    tokenizer,
    adapter: TrainableBaselineAdapter,
    rows: list[dict],
    dataset: str,
    method: str,
    pools: dict[str, list[dict]],
    pool_buckets: dict[str, dict[str, list[dict]]],
    args: argparse.Namespace,
    cfg: dict,
    device: torch.device,
    rank: int,
    world_size: int,
) -> list[dict]:
    if not rows:
        return []
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(rows) / max(world_size * args.batch_size_per_rank, 1)))
    total_steps = max(steps_per_epoch * args.epochs, 1)
    warmup_steps = max(int(total_steps * args.warmup_ratio), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    max_length = int(args.max_length or cfg.get("max_length", 2048))
    teacher_cache: dict[str, torch.Tensor] = {}
    loss_history: list[dict] = []
    global_batch = max(world_size * args.batch_size_per_rank, 1)

    for epoch in range(args.epochs):
        order = list(range(len(rows)))
        random.Random(f"{args.seed}:{dataset}:{method}:{epoch}").shuffle(order)
        epoch_loss_total = torch.zeros((), dtype=torch.float32, device=device)
        epoch_steps = 0

        for step in range(steps_per_epoch):
            local_indices = []
            base = step * global_batch + rank * args.batch_size_per_rank
            for offset in range(args.batch_size_per_rank):
                local_indices.append(order[(base + offset) % len(order)])
            local_rows = [rows[idx] for idx in local_indices]

            optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros((), dtype=torch.float32, device=device)
            for row in local_rows:
                with apply_adapter(model, adapter, train_mode=True, noise_scale=args.noise_scale if method == "i2cl" else 0.0):
                    student_scores = score_options(model, tokenizer, row["prompt"], row["options"], max_length, device)
                loss = option_loss(student_scores, row) * args.supervised_weight
                if method in {"live", "m2iv"} and args.distill_weight > 0:
                    if row["id"] not in teacher_cache:
                        teacher_prompt = make_task_fewshot_prompt(
                            row,
                            pools,
                            pool_buckets,
                            int(cfg.get("seed", 42)),
                            args.shots_per_label,
                        )
                        with torch.no_grad():
                            teacher_cache[row["id"]] = score_options(
                                model, tokenizer, teacher_prompt, row["options"], max_length, device
                            ).detach().cpu()
                    loss = loss + args.distill_weight * distill_loss(student_scores, teacher_cache[row["id"]], args.temperature)
                local_loss = local_loss + loss
            local_loss = local_loss / max(len(local_rows), 1)
            if args.reg_weight > 0:
                local_loss = local_loss + args.reg_weight * adapter.regularization()
            local_loss.backward()
            reduce_trainable_grads(adapter, world_size)
            torch.nn.utils.clip_grad_norm_(list(adapter.parameters()), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            epoch_loss_total = epoch_loss_total + local_loss.detach()
            epoch_steps += 1

        if world_size > 1:
            dist.all_reduce(epoch_loss_total, op=dist.ReduceOp.SUM)
        mean_loss = float(epoch_loss_total.item() / max(epoch_steps * world_size, 1))
        if rank == 0:
            loss_history.append({"epoch": epoch + 1, "loss": mean_loss, "lr": optimizer.param_groups[0]["lr"]})
            print(f"{method}/{dataset} epoch {epoch + 1}/{args.epochs} loss={mean_loss:.6f}")
    return loss_history


def save_adapter(adapter: TrainableBaselineAdapter, path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}, "metadata": metadata}, path)


def load_adapter(path: Path, method: str, context: dict[str, torch.Tensor], device: torch.device) -> TrainableBaselineAdapter:
    adapter = TrainableBaselineAdapter(method, context, device)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    adapter.load_state_dict(obj["state_dict"], strict=True)
    adapter.to(device)
    adapter.eval()
    for param in adapter.parameters():
        param.requires_grad_(False)
    return adapter


def train_adapters(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    configure_torch_determinism()
    set_seed(args.seed)
    rank, local_rank, world_size = rank_info()
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    tokenizer = load_tokenizer(cfg["model_path"])
    model = load_causal_lm_full_replica(cfg["model_path"], device)
    contexts = torch.load(args.contexts, map_location="cpu", weights_only=False)["vectors"]
    grouped_rows = load_grouped_train_rows(args.train_file, args.train_rows_per_dataset, args.seed)
    pools = read_json(args.pools_file)
    pool_buckets = {dataset: build_label_buckets(pool, dataset) for dataset, pool in pools.items()}
    methods = [method for method in args.methods if method in TRAINABLE_METHODS]
    datasets = args.datasets or ALL_DATASETS
    out_dir = ensure_dir(args.output_dir)

    for method in methods:
        for dataset in datasets:
            if dataset not in contexts:
                continue
            rows = grouped_rows.get(dataset, [])
            adapter = TrainableBaselineAdapter(method, contexts[dataset], device)
            loss_history = train_one_dataset(
                model,
                tokenizer,
                adapter,
                rows,
                dataset,
                method,
                pools,
                pool_buckets,
                args,
                cfg,
                device,
                rank,
                world_size,
            )
            if rank == 0:
                save_adapter(
                    adapter,
                    out_dir / method / f"{dataset}.pt",
                    {
                        "method": method,
                        "dataset": dataset,
                        "variant": "trainable_context_calibrated",
                        "epochs": args.epochs,
                        "train_rows": len(rows),
                        "loss_history": loss_history,
                        "context_path": str(args.contexts),
                    },
                )
                write_json(out_dir / method / f"{dataset}_train_log.json", loss_history)
            if world_size > 1:
                dist.barrier(device_ids=[local_rank])
    if world_size > 1:
        dist.destroy_process_group()


def eval_adapters(args: argparse.Namespace) -> None:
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
    contexts = torch.load(args.contexts, map_location="cpu", weights_only=False)["vectors"]
    max_length = int(args.max_length or cfg.get("max_length", 2048))
    rows = [normalize_scoring_row(row) for row in read_jsonl(args.eval_file)]
    rows = [row for row in rows if valid_row(row)]
    rows = rows[rank::world_size]
    methods = [method for method in args.methods if method in TRAINABLE_METHODS]
    adapters: dict[tuple[str, str], TrainableBaselineAdapter] = {}
    adapter_dir = Path(args.adapter_dir)
    for method in methods:
        for dataset in ALL_DATASETS:
            path = adapter_dir / method / f"{dataset}.pt"
            if path.exists() and dataset in contexts:
                adapters[(method, dataset)] = load_adapter(path, method, contexts[dataset], device)

    preds: list[dict] = []
    for row in tqdm(rows, disable=rank != 0):
        for method in methods:
            key = (method, row["dataset"])
            if key not in adapters:
                continue
            adapter = adapters[key]
            with torch.no_grad():
                with apply_adapter(model, adapter, train_mode=False):
                    option_scores = score_options(model, tokenizer, row["prompt"], row["options"], max_length, device)
            scores = option_scores.float().cpu().tolist()
            pred = row["options"][int(torch.tensor(scores).argmax().item())]
            preds.append(
                {
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "seed": row.get("seed"),
                    "method": method,
                    "baseline_variant": "trainable_context_calibrated",
                    "answer": row["answer"],
                    "prediction": pred,
                    "correct": pred == row["answer"],
                    "scores": dict(zip(row["options"], scores, strict=False)),
                }
            )

    output = ensure_dir(args.output)
    write_jsonl(output / f"predictions_rank{rank:02d}.jsonl", preds)
    if world_size > 1:
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract_contexts")
    extract_parser.add_argument("--config", required=True)
    extract_parser.add_argument("--pools-file", required=True)
    extract_parser.add_argument("--output", required=True)
    extract_parser.add_argument("--shots-per-label", type=int, default=5)
    extract_parser.add_argument("--max-length", type=int)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--contexts", required=True)
    train_parser.add_argument("--train-file", required=True)
    train_parser.add_argument("--pools-file", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--methods", nargs="+", default=list(TRAINABLE_METHODS))
    train_parser.add_argument("--datasets", nargs="+")
    train_parser.add_argument("--train-rows-per-dataset", type=int, default=128)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size-per-rank", type=int, default=1)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--weight-decay", type=float, default=1e-3)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.05)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--supervised-weight", type=float, default=1.0)
    train_parser.add_argument("--distill-weight", type=float, default=0.25)
    train_parser.add_argument("--temperature", type=float, default=2.0)
    train_parser.add_argument("--reg-weight", type=float, default=1e-4)
    train_parser.add_argument("--noise-scale", type=float, default=0.001)
    train_parser.add_argument("--shots-per-label", type=int, default=5)
    train_parser.add_argument("--max-length", type=int)
    train_parser.add_argument("--seed", type=int, default=42)

    eval_parser = subparsers.add_parser("eval")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--contexts", required=True)
    eval_parser.add_argument("--adapter-dir", required=True)
    eval_parser.add_argument("--eval-file", required=True)
    eval_parser.add_argument("--output", required=True)
    eval_parser.add_argument("--methods", nargs="+", default=list(TRAINABLE_METHODS))
    eval_parser.add_argument("--max-length", type=int)

    args = parser.parse_args()
    if args.command == "extract_contexts":
        extract_contexts(args)
    elif args.command == "train":
        train_adapters(args)
    elif args.command == "eval":
        eval_adapters(args)
    else:
        raise KeyError(args.command)


if __name__ == "__main__":
    main()
