from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.decomposition import PCA

from icr_repro.common import ensure_dir, write_json


def load_layer(raw_dir: Path, layer: int) -> tuple[np.ndarray, np.ndarray]:
    qs = []
    ks = []
    for path in sorted(raw_dir.glob(f"rank*_layer{layer:02d}.pt")):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["q"].numel() > 0:
            qs.append(obj["q"].float().numpy())
            ks.append(obj["k"].float().numpy())
    if not qs:
        raise RuntimeError(f"No raw Q/K shards found for layer {layer}")
    return np.concatenate(qs, axis=0), np.concatenate(ks, axis=0)


def fit_components(x: np.ndarray, rank: int, seed: int) -> tuple[torch.Tensor, list[float]]:
    pca = PCA(n_components=rank, svd_solver="randomized", random_state=seed)
    pca.fit(x)
    comps = torch.from_numpy(pca.components_.T).contiguous().to(torch.float16)
    return comps, [float(v) for v in pca.explained_variance_ratio_]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output = ensure_dir(args.output)
    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {"rank": args.rank, "layers": args.layers, "explained_variance": {}}

    for layer in range(args.layers):
        print(f"Fitting layer {layer + 1}/{args.layers}", flush=True)
        q, k = load_layer(raw_dir, layer)
        uq, q_ev = fit_components(q, args.rank, args.seed)
        uk, k_ev = fit_components(k, args.rank, args.seed)
        tensors[f"uq.layer{layer}"] = uq
        tensors[f"uk.layer{layer}"] = uk
        meta["explained_variance"][str(layer)] = {"q": q_ev, "k": k_ev}

    save_file(tensors, str(output / "pids_rank8.safetensors"))
    write_json(output / "pids_meta.json", meta)
    print(f"Saved PID PCA tensors to {output}", flush=True)


if __name__ == "__main__":
    main()
