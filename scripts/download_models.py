from __future__ import annotations
import argparse, json
from pathlib import Path
from modelscope import snapshot_download
MODELS = {
    "llama2_7b": ("modelscope/Llama-2-7b-ms", "Llama-2-7b-ms"),
    "qwen2_5_7b": ("qwen/Qwen2.5-7B", "Qwen2.5-7B"),
    "encoder": ("sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"),
}
ALLOW_PATTERNS = ["*.json", "*.txt", "*.md", "*.model", "*.tiktoken", "*.safetensors", "tokenizer.*", "vocab.*", "merges.txt", "LICENSE*", "README*"]
IGNORE_PATTERNS = ["*.bin", "*.bin.*", "*.h5", "*.msgpack", "*.ot"]
def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--model-root", default="models")
    ap.add_argument("--manifest", default="outputs/icr_full/models_manifest.json")
    ap.add_argument("--max-workers", type=int, default=4)
    args=ap.parse_args()
    root=Path(args.model_root); root.mkdir(parents=True, exist_ok=True); manifest={}
    for name,(model_id,dirname) in MODELS.items():
        local_dir=root/dirname; local_dir.mkdir(parents=True, exist_ok=True)
        path=snapshot_download(model_id, local_dir=str(local_dir), allow_patterns=ALLOW_PATTERNS, ignore_patterns=IGNORE_PATTERNS, max_workers=args.max_workers)
        manifest[name]={"model_id":model_id,"local_dir":str(local_dir),"download_path":str(path)}
    out=Path(args.manifest); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding="utf-8")
    print(f"wrote {out}")
if __name__ == "__main__": main()
