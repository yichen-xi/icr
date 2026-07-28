from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from icr_repro.common import set_seed, shard_rows, write_jsonl, read_jsonl
from icr_repro.prompts import answer_variants
from icr_repro.router.model import ICRRouter, active_late_layers

def test_seed_is_repeatable() -> None:
    set_seed(42); a=np.random.rand(3); x=torch.rand(3)
    set_seed(42); np.testing.assert_allclose(a,np.random.rand(3)); torch.testing.assert_close(x,torch.rand(3))

def test_shard_rows_is_deterministic_and_disjoint() -> None:
    rows=list(range(12)); shards=[shard_rows(rows,r,4) for r in range(4)]
    assert sorted(v for shard in shards for v in shard)==rows
    assert all(set(shards[i]).isdisjoint(shards[j]) for i in range(4) for j in range(i+1,4))

def test_jsonl_roundtrip(tmp_path: Path) -> None:
    p=tmp_path/'x.jsonl'; rows=[{'b':2,'a':'x'},{'z':[1,2]}]; write_jsonl(p,rows); assert read_jsonl(p)==rows

def test_active_late_layers() -> None:
    assert active_late_layers(32)==list(range(21,32))
    assert active_late_layers(28)==list(range(18,28))

def test_router_shapes() -> None:
    router=ICRRouter(encoder_dim=8,num_layers=3,num_heads=2,rank=4,hidden_dim=16)
    alpha,gamma=router(torch.zeros(5,8)); assert alpha.shape==(5,3,4); assert gamma.shape==(5,3,2)

def test_answer_variants_include_plain_answer() -> None:
    assert 'A' in answer_variants('A')
