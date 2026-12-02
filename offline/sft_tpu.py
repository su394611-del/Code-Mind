"""Full-parameter FIM SFT for CodeMind on Cloud TPU v5e, sharded across every chip.

Trains all of Qwen2.5-Coder-1.5B plus the sparse MoE (routers and rank-8 expert
adapters in the last two decoder layers) with PyTorch/XLA FSDP:

* FP32 master weights, gradients and AdamW state are sharded across the chips
  (about 6 GB per chip on 4 chips instead of ~24 GB on one); every decoder
  layer is its own FSDP unit, so only one layer is gathered at a time.
* Forward/backward run in bfloat16, the v5e's native matrix type.
* Every batch is padded to --max-length, so XLA compiles the step once.
* Each chip reads a different slice of the FIM shards (data parallel).

Run on the TPU VM from the project root (launch_tpu.ps1 does this for you):

    python3 offline/sft_tpu.py --data data/fim-stack/train \
        --eval-data data/fim-stack/validation --output-dir checkpoints/codemind_sft --steps 30000

Outputs in --output-dir/final:
    base/             the fine-tuned Qwen2 checkpoint (bf16 safetensors + tokenizer)
    moe.safetensors   routers and expert adapters
Run it on the laptop with:
    python offline/run_moe_fim.py --checkpoint <dir>/final/base --moe-weights <dir>/final/moe.safetensors
"""

import argparse
import json
import math
import os
import shutil
import sys
from functools import partial
from itertools import islice
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PJRT_DEVICE", "TPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

from fim_training_state import FIMShards, checkpoint_identity
from qwen_sparse_mlp import SparseQwenAdapterMLP, install_sparse_mlps
from run_moe_fim import DEFAULT_CHECKPOINT, FIM_TOKENS, HYBRID_ATTENTION_METADATA, hybrid_attention_config
from train_moe_router import fit_context

MOE_MARKERS = (".mlp.router.", ".mlp.adapters.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Local Base checkpoint.")
    parser.add_argument("--data", type=Path, required=True, help="FIM JSONL file or directory of part-*.jsonl.")
    parser.add_argument("--eval-data", type=Path, help="Validation JSONL file or directory (optional).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Examples per chip per micro-step. 4 fits a v5e chip's 16 GB at 512 tokens; "
                             "try 8 (or add --gradient-checkpointing) for more throughput.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Micro-steps per optimizer step.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate for the Base weights.")
    parser.add_argument("--moe-lr", type=float, default=1e-4, help="Peak learning rate for routers and adapters.")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor as a share of peak.")
    parser.add_argument("--balance-weight", type=float, default=0.01)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--attention-window", type=int, help="Hybrid attention local window (omit for full).")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Recompute layer activations in backward: less HBM, ~30%% slower.")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--eval-batches", type=int, default=8, help="Validation batches per chip per evaluation.")
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--resume", action="store_true", help="Continue from --output-dir/ckpt/latest.")
    parser.add_argument("--init-moe", type=Path,
                        help="Start the routers/adapters from this moe.safetensors (use with --checkpoint "
                             "<export>/base to continue a run exported from a different chip count).")
    parser.add_argument("--continue-data", type=Path,
                        help="progress.json from export_tpu_checkpoint.py: skip the examples already trained on "
                             "(same training data required).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum, args.max_length, args.log_every) < 1:
        parser.error("Steps, batch size, accumulation, token limit and log interval must be positive.")
    if (args.output_dir / "final").exists():
        parser.error(f"{args.output_dir / 'final'} already exists; choose a new --output-dir.")
    if args.resume and not (args.output_dir / "ckpt" / "latest").is_file():
        parser.error(f"No checkpoint to resume in {args.output_dir / 'ckpt'}.")
    for path in (args.init_moe, args.continue_data):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    if args.resume and (args.init_moe or args.continue_data):
        parser.error("--resume already restores weights and data position; drop --init-moe/--continue-data.")
    return args


# --------------------------------------------------------------------------- data

def encode(tokenizer, marker_ids, row, max_length):
    prefix, middle, suffix = row["prefix"], row["middle"], row["suffix"]
    if not all(isinstance(text, str) for text in (prefix, middle, suffix)) or not middle:
        raise ValueError("prefix, middle and suffix must be strings with a nonempty middle.")
    if any(token in text for text in (prefix, middle, suffix) for token in FIM_TOKENS):
        raise ValueError("Use plain code without embedded FIM markers.")
    pre, suf, mid = FIM_TOKENS
    ids = tokenizer.encode(f"{pre}{prefix}{suf}{suffix}{mid}{middle}", add_special_tokens=False)
    first_middle = ids.index(marker_ids[2]) + 1
    if first_middle == len(ids):
        raise ValueError("The tokenizer produced no tokens for the middle.")
    ids.append(tokenizer.eos_token_id)
    if len(ids) > max_length:
        ids, first_middle = fit_context(ids, first_middle, marker_ids, max_length)
    return ids, first_middle


def make_batch(encoded, batch_size, max_length, pad_id):
    """Right-pad to a fixed shape; causal attention never sees the padding.
    Only the middle and EOS are scored (label -100 elsewhere)."""
    inputs = torch.full((batch_size, max_length), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
    real = torch.zeros((batch_size, max_length), dtype=torch.bool)
    for row, item in enumerate(encoded):
        if item is None:
            continue
        ids, first_middle = item
        length = len(ids)
        inputs[row, :length] = torch.tensor(ids)
        labels[row, first_middle:length] = inputs[row, first_middle:length]
        real[row, :length] = True
    return inputs, labels, real


def encode_rows(rows, tokenizer, marker_ids, max_length):
    encoded, skipped = [], 0
    for _path, _line, raw, _cursor in rows:
        try:
            encoded.append(encode(tokenizer, marker_ids, json.loads(raw), max_length))
        except (ValueError, KeyError, TypeError):
            encoded.append(None)
            skipped += 1
    return encoded, skipped


# -------------------------------------------------------------------------- model

class XlaFriendlyAdapterMLP(SparseQwenAdapterMLP):
    """SparseQwenAdapterMLP with explicit casts, so it runs when FSDP computes in
    bfloat16. Same parameters and math; routing weights stay in FP32."""

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        intermediate = self.base.act_fn(self.base.gate_proj(tokens)) * self.base.up_proj(tokens)
        output = self.base.down_proj(intermediate)
        scores, choices = self.router(tokens.to(self.router.weight.dtype)).float().topk(self.top_k, dim=-1)
        weights = scores.softmax(dim=-1)
        experts = len(self.adapters)
        routing = weights.new_zeros(tokens.shape[0], experts).scatter(1, choices, weights)
        down = torch.cat([adapter[0].weight for adapter in self.adapters])
        up = torch.cat([adapter[1].weight for adapter in self.adapters], dim=1)
        low = (intermediate.to(down.dtype) @ down.t()).float()
        low = (low.view(tokens.shape[0], experts, -1) * routing.unsqueeze(-1)).flatten(1)
        correction = (low.to(up.dtype) @ up.t()).float()
        return (output.float() + correction).to(output.dtype).reshape_as(hidden_states)


def build_model(args, checkpoint):
    from transformers import AutoModelForCausalLM

    kwargs = {}
    if args.attention_window is not None:
        kwargs["config"] = hybrid_attention_config(checkpoint, args.attention_window)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager", **kwargs,
    )
    if model.config.model_type != "qwen2":
        raise SystemExit("Expected a Qwen2 checkpoint.")
    # Qwen2.5-Coder-1.5B ties lm_head to the input embeddings and stores only one copy.
    # Under multi-process launch Transformers can leave lm_head unmaterialized, so tie it here.
    if getattr(model.config, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight
    unloaded = [name for name, parameter in model.named_parameters() if parameter.is_meta]
    if unloaded:
        raise SystemExit(f"Checkpoint weights failed to load: {unloaded[:5]}")
    layers = len(model.model.layers)
    install_sparse_mlps(model, layer_indices=(layers - 2, layers - 1), adapter_rank=args.adapter_rank)
    for module in model.modules():
        if type(module) is SparseQwenAdapterMLP:
            module.__class__ = XlaFriendlyAdapterMLP
    model.config.use_cache = False
    return model.requires_grad_(True).train()


def is_moe(name):
    return any(marker in name for marker in MOE_MARKERS)


def clean_name(name):
    for wrapper in ("_fsdp_wrapped_module.", "_fpw_module.", "_checkpoint_wrapped_module.", "module."):
        name = name.replace(wrapper, "")
    return name


def lr_factor(step, args):
    if step < args.warmup_steps:
        return (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps))
    return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(item) for item in value)
    return value


# --------------------------------------------------------------------- checkpoints

def save_checkpoint(args, model, optimizer, step, cursor, run, rank, xm):
    """Each chip writes its own shard (no gather); chip 0 then points 'latest' at it."""
    ckpt_root = args.output_dir / "ckpt"
    target = ckpt_root / f"step-{step:07d}"
    target.mkdir(parents=True, exist_ok=True)
    state = to_cpu({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "shard_metadata": model.get_shard_metadata()})
    torch.save(state, target / f"rank-{rank}.pt")
    xm.rendezvous(f"ckpt-{step}")
    if rank == 0:
        (target / "meta.json").write_text(json.dumps({"step": step, "cursor": list(cursor), "run": run}))
        (ckpt_root / "latest").write_text(target.name)
        for old in ckpt_root.glob("step-*"):
            if old.name != target.name:
                shutil.rmtree(old, ignore_errors=True)
        print(f"Saved checkpoint at step {step}: {target}", flush=True)
    xm.rendezvous(f"ckpt-done-{step}")


def load_checkpoint(args, model, optimizer, run, rank):
    ckpt_root = args.output_dir / "ckpt"
    target = ckpt_root / (ckpt_root / "latest").read_text().strip()
    meta = json.loads((target / "meta.json").read_text())
    if meta["run"] != run:
        raise SystemExit("The checkpoint needs the same Base, data, chip count, batch size, accumulation, "
                         "token limit, adapter rank and attention window.")
    state = torch.load(target / f"rank-{rank}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return meta["step"], tuple(meta["cursor"])


def write_export(checkpoint, attention_window, shards, target):
    """Merge per-chip FSDP shards (from any chip count) into a plain Qwen2 checkpoint
    plus the MoE routers/adapters, both loadable by run_moe_fim.py."""
    from safetensors.torch import save_file
    from torch_xla.distributed.fsdp import consolidate_sharded_state_dicts
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    full = consolidate_sharded_state_dicts([s["model"] for s in shards], shards[0]["shard_metadata"])
    full = {clean_name(name): tensor for name, tensor in full.items()}
    moe = {name: tensor.contiguous() for name, tensor in full.items() if is_moe(name)}
    base = {name.replace(".mlp.base.", ".mlp."): tensor for name, tensor in full.items() if not is_moe(name)}

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if attention_window is not None:
        config = hybrid_attention_config(checkpoint, attention_window)
    plain = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    missing, unexpected = plain.load_state_dict(base, strict=False)
    missing = [name for name in missing if name != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"Export mismatch. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    plain.tie_weights()
    (target / "base").mkdir(parents=True, exist_ok=True)
    plain.to(torch.bfloat16).save_pretrained(target / "base", safe_serialization=True)
    AutoTokenizer.from_pretrained(checkpoint, local_files_only=True).save_pretrained(target / "base")
    metadata = {HYBRID_ATTENTION_METADATA: str(attention_window)} if attention_window else None
    save_file(moe, target / "moe.safetensors", metadata=metadata)


def export_final(args, checkpoint, model, rank, world, xm):
    """Gather the shards on chip 0, then write a plain Qwen2 checkpoint plus the MoE weights."""
    final = args.output_dir / "final"
    shard_dir = args.output_dir / "final-shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    torch.save(to_cpu({"model": model.state_dict(), "shard_metadata": model.get_shard_metadata()}),
               shard_dir / f"rank-{rank}.pt")
    xm.rendezvous("export-shards")
    if rank == 0:
        shards = [torch.load(shard_dir / f"rank-{r}.pt", map_location="cpu", weights_only=False) for r in range(world)]
        write_export(checkpoint, args.attention_window, shards, final)
        shutil.rmtree(shard_dir, ignore_errors=True)
        print(f"Exported fine-tuned Base to {final / 'base'} and MoE weights to {final / 'moe.safetensors'}",
              flush=True)
    xm.rendezvous("export-done")


# -------------------------------------------------------------------------- train

def worker(_index, args):
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    from torch_xla.distributed.fsdp import XlaFullyShardedDataParallel as FSDP, checkpoint_module
    from torch_xla.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from transformers import AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

    device = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    master = rank == 0
    torch.manual_seed(args.seed)  # Identical initial MoE weights on every chip before sharding.

    checkpoint = args.checkpoint.resolve()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    marker_ids = tokenizer.convert_tokens_to_ids(list(FIM_TOKENS))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = build_model(args, checkpoint)
    if args.init_moe:
        from safetensors.torch import load_file

        tensors = load_file(args.init_moe)
        params = {name: p for name, p in model.named_parameters() if is_moe(name)}
        if tensors.keys() != params.keys() or any(tensors[n].shape != p.shape for n, p in params.items()):
            raise SystemExit("--init-moe does not match this model's routers/adapters (check --adapter-rank).")
        with torch.no_grad():
            for name, parameter in params.items():
                parameter.copy_(tensors[name].to(parameter.dtype))
    wrap_kwargs = dict(compute_dtype=torch.bfloat16, auto_wrap_policy=partial(
        transformer_auto_wrap_policy, transformer_layer_cls={Qwen2DecoderLayer}))
    if args.gradient_checkpointing:
        wrap_kwargs["auto_wrapper_callable"] = lambda module, *a, **k: FSDP(checkpoint_module(module), *a, **k)
    model = FSDP(model, **wrap_kwargs)

    captured = []
    for module in model.modules():
        if isinstance(module, SparseQwenAdapterMLP):
            module.router.register_forward_hook(
                lambda _m, _i, logits, top_k=module.top_k: captured.append((logits, top_k)))

    # Every FSDP unit owns its own shards; pair each with its original name.
    named = []
    for module_name, module in model.named_modules():
        if isinstance(module, FSDP):
            prefix = clean_name(module_name + ".") if module_name else ""
            named.extend((prefix + clean_name(p._orig_name), p) for p in module.sharded_params)
    groups = {"moe": [], "decay": [], "no_decay": []}
    for name, parameter in named:
        if is_moe(name):
            groups["moe"].append(parameter)
        elif parameter._orig_size.numel() > 1 and len(parameter._orig_size) >= 2 and "embed" not in name:
            groups["decay"].append(parameter)
        else:
            groups["no_decay"].append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": groups["decay"], "lr": args.lr, "weight_decay": args.weight_decay, "peak": args.lr},
        {"params": groups["no_decay"], "lr": args.lr, "weight_decay": 0.0, "peak": args.lr},
        {"params": groups["moe"], "lr": args.moe_lr, "weight_decay": 0.0, "peak": args.moe_lr},
    ], betas=(0.9, 0.95), eps=1e-8)

    shards = FIMShards(args.data)
    run = {
        "base": checkpoint_identity(checkpoint), "data": shards.identity, "world": world,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_length": args.max_length,
        "adapter_rank": args.adapter_rank, "attention_window": args.attention_window,
    }
    run = json.loads(json.dumps(run))  # Same types as after a JSON round trip.
    step, cursor = 0, (0, 0, 0)
    if args.resume:
        step, cursor = load_checkpoint(args, model, optimizer, run, rank)
    elif args.continue_data:
        progress = json.loads(args.continue_data.read_text())
        same = lambda identity: [(Path(path).name, size) for path, size, *_ in identity]
        if same(progress["data"]) != same(shards.identity):
            raise SystemExit("--continue-data came from different training data; it only applies to the same files.")
        cursor = tuple(progress["cursor"])
        if master:
            print(f"Continuing after the {progress['examples_seen']:,} examples already trained "
                  f"(earlier run on {progress['world']} chips).", flush=True)
    if step >= args.steps:
        raise SystemExit("--steps is a total target and must exceed the checkpoint step.")

    eval_batches = []
    if args.eval_data:
        rows = list(islice(FIMShards(args.eval_data).rows(), args.eval_batches * world * args.batch_size))
        for index in range(args.eval_batches):
            start = (index * world + rank) * args.batch_size
            encoded, _ = encode_rows(rows[start:start + args.batch_size], tokenizer, marker_ids, args.max_length)
            if encoded:
                eval_batches.append(make_batch(encoded, args.batch_size, args.max_length, pad_id))

    per_micro = world * args.batch_size
    per_step = per_micro * args.grad_accum
    if master:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        counts = {key: sum(p._orig_size.numel() for p in params) for key, params in groups.items()}
        print(f"Full SFT on {world} TPU chip(s) from step {step}: {args.batch_size} x {args.grad_accum} examples "
              f"per chip per step ({per_step} total), {args.max_length} tokens. Trainable parameters: "
              f"{sum(counts.values()):,} (MoE {counts['moe']:,}). "
              "The first steps compile for a few minutes.", flush=True)

    def forward_loss(inputs, labels, real):
        captured.clear()
        logits = model(input_ids=inputs, use_cache=False).logits
        targets = labels[:, 1:]
        token_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                     ignore_index=-100, reduction="sum")
        fim_loss = token_loss / (targets != -100).sum().clamp(min=1)
        mask = real.reshape(-1, 1).float()
        tokens = mask.sum().clamp(min=1)
        balance = []
        for scores, top_k in captured:
            scores = scores.float()
            probabilities = (scores.softmax(dim=-1) * mask).sum(dim=0) / tokens
            choices = scores.topk(top_k, dim=-1).indices
            picks = F.one_hot(choices, num_classes=scores.shape[-1]).float().sum(dim=1) / top_k
            shares = (picks * mask).sum(dim=0) / tokens
            balance.append(scores.shape[-1] * (probabilities * shares).sum())
        balance_loss = torch.stack(balance).mean() if balance else fim_loss.new_zeros(())
        return fim_loss, balance_loss

    def evaluate():
        if not eval_batches:
            return None
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for batch in eval_batches:
                fim_loss, _ = forward_loss(*(t.to(device) for t in batch))
                total = total + fim_loss
                xm.mark_step()
        total = xm.all_reduce(xm.REDUCE_SUM, total) / (world * len(eval_batches))
        return total.item()

    rows = shards.rows(cursor)
    skipped = 0
    last_step, last_time = step, perf_counter()
    exhausted = False
    while step < args.steps and not exhausted:
        factor = lr_factor(step, args)
        for group in optimizer.param_groups:
            group["lr"] = group["peak"] * factor
        optimizer.zero_grad(set_to_none=True)
        for _micro in range(args.grad_accum):
            chunk = list(islice(rows, per_micro))
            if len(chunk) < per_micro:
                exhausted = True
                break
            encoded, bad = encode_rows(chunk[rank * args.batch_size:(rank + 1) * args.batch_size],
                                       tokenizer, marker_ids, args.max_length)
            skipped += bad
            cursor = chunk[-1][3]
            inputs, labels, real = (t.to(device) for t in make_batch(encoded, args.batch_size, args.max_length, pad_id))
            fim_loss, balance_loss = forward_loss(inputs, labels, real)
            ((fim_loss + args.balance_weight * balance_loss) / args.grad_accum).backward()
            xm.mark_step()
        if exhausted:
            break
        grad_norm = model.clip_grad_norm_(1.0)
        optimizer.step()
        xm.mark_step()
        step += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            metrics = {"fim_loss": fim_loss.item(), "balance_loss": balance_loss.item(), "grad_norm": grad_norm.item()}
            if master:
                now = perf_counter()
                print(json.dumps({
                    "step": step, "examples_per_second": round((step - last_step) * per_step / (now - last_time), 1),
                    "lr": float(f"{optimizer.param_groups[0]['lr']:.3g}"),
                    **{key: round(value, 4) for key, value in metrics.items()},
                    "skipped_chip0": skipped,
                }), flush=True)
                last_step, last_time = step, perf_counter()
        if args.eval_every and step % args.eval_every == 0:
            eval_loss = evaluate()
            if master and eval_loss is not None:
                print(json.dumps({"step": step, "eval_fim_loss": round(eval_loss, 4)}), flush=True)
                last_time = perf_counter()
        if args.checkpoint_every and step % args.checkpoint_every == 0 and step < args.steps:
            save_checkpoint(args, model, optimizer, step, cursor, run, rank, xm)
            last_time = perf_counter()

    if master and exhausted:
        print(f"Training data exhausted at step {step}.", flush=True)
    if not (args.eval_every and step % args.eval_every == 0):
        eval_loss = evaluate()
        if master and eval_loss is not None:
            print(json.dumps({"step": step, "eval_fim_loss": round(eval_loss, 4)}), flush=True)
    export_final(args, checkpoint, model, rank, world, xm)
    if master:
        print(f"Finished at step {step}.", flush=True)


def main():
    args = parse_args()
    import torch_xla.distributed.xla_multiprocessing as xmp

    xmp.spawn(worker, args=(args,))


if __name__ == "__main__":
    main()
