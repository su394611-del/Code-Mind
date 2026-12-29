"""Turn the latest sft_tpu.py checkpoint into a plain model you can keep or move.

The checkpoint is split into one shard per TPU chip and only resumes on the same
chip count. This merges the shards (from any chip count) into:

    <target>/base/            fine-tuned Qwen2 checkpoint (bf16) + tokenizer
    <target>/moe.safetensors  routers and adapters
    <target>/progress.json    step, examples seen and data position

It runs on the CPU, so it is safe to use while training continues on the chips.

    python3 offline/export_tpu_checkpoint.py --output-dir checkpoints/codemind_sft

Continue on another TPU (e.g. 8 chips) with sft_tpu.py:
    --checkpoint <target>/base --init-moe <target>/moe.safetensors --continue-data <target>/progress.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["PJRT_DEVICE"] = "CPU"  # Never touch the TPU chips that training is using.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from sft_tpu import write_export


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="The sft_tpu.py --output-dir.")
    parser.add_argument("--target", type=Path, help="Where to write (default: <output-dir>/export-step-N).")
    args = parser.parse_args()

    root = args.output_dir / "ckpt"
    if not (root / "latest").is_file():
        raise SystemExit(f"No checkpoint yet in {root} (one is saved every --checkpoint-every steps).")
    source = root / (root / "latest").read_text().strip()
    meta = json.loads((source / "meta.json").read_text())
    run = meta["run"]
    target = args.target or args.output_dir / f"export-{source.name}"
    if target.exists():
        raise SystemExit(f"{target} already exists.")

    print(f"Merging {run['world']} chip shards from {source} (step {meta['step']:,})...", flush=True)
    shards = []
    for rank in range(run["world"]):
        state = torch.load(source / f"rank-{rank}.pt", map_location="cpu", weights_only=False)
        state.pop("optimizer", None)  # Weights only: keeps memory and the export small.
        shards.append(state)
    checkpoint = Path(run["base"][0][0]).parent
    write_export(checkpoint, run["attention_window"], shards, target)

    per_step = run["world"] * run["batch_size"] * run["grad_accum"]
    progress = {
        "step": meta["step"], "examples_seen": meta["step"] * per_step, "cursor": meta["cursor"],
        "world": run["world"], "batch_size": run["batch_size"], "grad_accum": run["grad_accum"],
        "max_length": run["max_length"], "attention_window": run["attention_window"], "data": run["data"],
    }
    (target / "progress.json").write_text(json.dumps(progress, indent=1))
    print(f"Exported step {meta['step']:,} ({progress['examples_seen']:,} examples) to {target}", flush=True)


if __name__ == "__main__":
    main()
