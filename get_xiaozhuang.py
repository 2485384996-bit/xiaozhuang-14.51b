"""Download one verified Xiaozhuang release, or verify existing files offline.

Run with Python 3.10 or newer. 'plan' and 'check' need only Python.
Only 'get' uses huggingface_hub. No base model or inference is requested.
The signed-in user's access token is never needed for these public releases.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

HUB = "https://huggingface.co"
RELEASES = {
    "mix291": "lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF",
    "35b": "lougic/Xiaozhuang-35B-DPO224-LoRA",
    "8b": "lougic/Xiaozhuang-8B-Writer-LoRA-v8",
    "4b": "lougic/Xiaozhuang-4B-V14-LoRA",
    "q3": "lougic/Xiaozhuang-14.51B-PureKD-Q3_K_S-GGUF",
    "pure": "lougic/Xiaozhuang-14.51B-PureKD-BF16",
    "mixed": "lougic/Xiaozhuang-14.51B-HybridKD-BF16",
    "dpo": "lougic/Xiaozhuang-35B-DPO-Checkpoints",
    "writer": "lougic/Xiaozhuang-8B-Writer-v8-Checkpoints",
}
CHECKPOINTS = {n: ("dpo", n) for n in ("dpo170", "dpo184", "dpo187-step55", "dpo187")}
for arm, steps in {"A": [50, 100, 200, 250, 300], "B": [50, 100, 150, 159],
                   "C": [50, 100, 150, 200]}.items():
    for step in steps:
        CHECKPOINTS[f"writer-{arm.lower()}{step}"] = ("writer", f"mixed{arm}-s{step}")
BUNDLES = {
    "mix291": ("mix291", ".gguf"),
    "35b-peft": ("35b", ".safetensors"),
    "35b-gguf": ("35b", ".gguf"),
    "8b-a150": ("8b", ".safetensors"),
    "8b-all": ("8b", ".safetensors"),
    "4b-v14": ("4b", ".safetensors"),
    "q3": ("q3", ".gguf"),
    "pure-bf16": ("pure", ".safetensors"),
    "hybrid-bf16": ("mixed", ".safetensors"),
    **{n: (v[0], ".safetensors") for n, v in CHECKPOINTS.items()},
}
PIN = "a1b649f3118a487bdaf7f5c5411d1d4d511f915f316c26a3266d05d2ad780565"


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def select(index, name):
    key, suffix = BUNDLES[name]
    info = index[key]
    repo = RELEASES[key]
    revision = info["commit"]
    require(info["url"] == HUB + "/" + repo and info["public"] is True, "Unexpected repository")
    require(re.fullmatch("[a-f0-9]{40}", revision), "Invalid revision")
    files = {}
    for row in info["files"]:
        path = row["file"]
        parts = PurePosixPath(path)
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", path)
                and parts.as_posix() == path and ".." not in parts.parts
                and not parts.is_absolute() and path not in files, "Invalid path")
        if path.startswith("variants/") and name != "8b-all":
            continue
        if name in CHECKPOINTS and "/" in path and parts.parts[0] != CHECKPOINTS[name][1]:
            continue
        if path.endswith((".safetensors", ".gguf")) and not path.endswith(suffix):
            continue
        if name == "35b-gguf" and path in {"adapter_config.json", "dialogue.py"}:
            continue
        require(row["bytes"] > 0 and re.fullmatch("[a-f0-9]{64}", row["sha256"]), "Invalid digest")
        files[path] = (row["bytes"], row["sha256"])
    full = key in {"pure", "mixed"}
    count = 22 if full else (4 if name == "8b-all" else 1)
    require(sum(p.endswith(suffix) for p in files) == count, "File set incomplete")
    if full:
        shards = {f"model-{i:05}-of-00022.safetensors" for i in range(1, 23)}
        require(shards.issubset(files) and {"model.safetensors.index.json", "config.json", "tokenizer.json",
                                          "tokenizer_config.json", "verify.py", "generate.py"}.issubset(files),
                "Missing BF16 files")
    for p in files:
        if p.endswith(".safetensors") and not full:
            config = PurePosixPath(p).with_name("adapter_config.json").as_posix()
            require(config in files, "Missing adapter config")
    return repo, revision, files


def verify(path, size, digest):
    require(path.is_file() and path.stat().st_size == size, "Wrong length for " + path.name)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(4 << 20), b""):
            h.update(piece)
    require(h.hexdigest() == digest, "SHA-256 mismatch for " + path.name)


def run(index, what, name, dest, docs_only=False):
    repo, revision, files = select(index, name)
    if docs_only:
        files = {p: v for p, v in files.items() if not p.endswith((".gguf", ".safetensors"))}
    folder = dest.expanduser().resolve() / (name + "-" + revision[:12])
    total = sum(n for n, _ in files.values())
    print(repo, revision)
    print(f"{len(files)} files / {total:,} bytes -> {folder}")
    if what == "plan":
        for path, (size, _) in files.items():
            print(f"{size:>14,}  {path}")
        return
    missing = []
    require(not folder.is_symlink() and folder.resolve().parent == dest.expanduser().resolve(), "Unsafe folder")
    for path, (size, digest) in files.items():
        target = folder / path
        require(not target.is_symlink() and target.resolve().is_relative_to(folder), "Unexpected link")
        if target.exists():
            verify(target, size, digest)
            print("OK", path)
        else:
            missing.append(path)
    if missing and what == "check":
        raise ValueError("Missing files: " + ", ".join(missing))
    if missing:
        cache = folder / ".cache"
        require(not cache.is_symlink() and cache.resolve().is_relative_to(folder), "Unexpected cache link")
        from huggingface_hub import hf_hub_download
        for path in sorted(missing, key=lambda p: files[p][0]):
            target = folder / path
            require(not target.exists() and not target.is_symlink(), "Existing path would change")
            saved = hf_hub_download(repo, path, endpoint=HUB, revision=revision, local_dir=folder,
                                    token=False, etag_timeout=45)
            require(Path(saved).resolve() == target.resolve(), "Unexpected download path")
            verify(target, *files[path])
            print("OK", path)
    print("Selected files verified.", "Text files only." if docs_only else "SHA-256 OK.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "get", "check"])
    ap.add_argument("bundle", choices=list(BUNDLES))
    ap.add_argument("--dest", default=Path("xiaozhuang-models"), type=Path, help="Parent directory")
    ap.add_argument("--docs-only", action="store_true", help="Skip all weights")
    args = ap.parse_args()
    data = Path(__file__).with_name("CHECKPOINTS.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == PIN, "Keep the unmodified release manifest next to this script.")
    receipt = json.loads(data)
    index = {**receipt["huggingface"], **receipt.get("research", {})}
    run(index, args.action, args.bundle, args.dest, args.docs_only)


if __name__ == "__main__":
    try:
        main()
    except ImportError:
        sys.exit("Download mode requires huggingface_hub. Run python -m pip install huggingface_hub")
    except (OSError, ValueError, KeyError) as e:
        sys.exit("Stopped: " + (str(e) if type(e) == ValueError else type(e).__name__))
    except Exception as e:
        sys.exit(f"Download stopped ({type(e).__name__}). Check connectivity and re-run the same command.")
