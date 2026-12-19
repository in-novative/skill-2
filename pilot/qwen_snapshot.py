"""Download a pinned Qwen snapshot or verify an already staged local copy."""
import argparse
import hashlib
import json
from pathlib import Path

# See the Qwen repositories' revision and individual safetensors file pages.
SNAPSHOTS = {
    "4B": ("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", (
        "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
        "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188")),
    "2B": ("15852e8c16360a2fea060d615a32b45270f8a8fc", (
        "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",)),
}
META = ["config.json", "tokenizer_config.json", "tokenizer.json",
        "chat_template.jinja", "model.safetensors.index.json"]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SNAPSHOTS, default="4B")
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="No weights, test tokenizer only")
    parser.add_argument("--check-only", action="store_true", help="Offline verification, no downloads")
    args = parser.parse_args()
    repo = "Qwen/Qwen3.5-" + args.size
    rev, hashes = SNAPSHOTS[args.size]
    weights = {f"model.safetensors-{i:05d}-of-{len(hashes):05d}.safetensors": sha
               for i, sha in enumerate(hashes, 1)}
    path = args.dir
    if (path / "adapter_config.json").exists() or {p.name for p in path.glob("*.safetensors")} - weights.keys():
        raise SystemExit("Unexpected weights or adapter. Choose a separate empty directory.")
    if not args.check_only:
        from huggingface_hub import snapshot_download
        files = META + ["LICENSE", "README.md", "merges.txt", "vocab.json"]
        if not args.metadata_only:
            files.extend(weights)
        snapshot_download(repo, revision=rev, local_dir=path, allow_patterns=files,
                          token=False, max_workers=2)
    index = json.loads((path / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != set(weights):
        raise SystemExit("Shard list mismatch. Verify model size and revision.")
    info = {name: digest(path / name) for name in META}
    print("Config/tokenizer/index SHA256:", json.dumps(info), flush=True)
    if args.metadata_only:
        print("Metadata only. Weights NOT verified.")
        return
    for name, expected in weights.items():
        if digest(path / name) != expected:
            raise SystemExit(f"SHA256 mismatch: {name}")
        print("SHA256 OK", name, flush=True)
    print(repo, "weights verified against", rev)


if __name__ == "__main__":
    main()
