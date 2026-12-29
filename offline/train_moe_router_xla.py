"""Train CodeMind's sparse routers and expert adapters on Cloud TPU with PyTorch/XLA.

Runs on one TPU chip, or data-parallel across every chip on the TPU VM
(for example all 4 chips of a v5litepod-4). The frozen Qwen2.5-Coder Base
runs in bfloat16; routers and rank-8 expert adapters train in FP32, matching
the parameter names of train_moe_router.py --device cuda, so run_moe_fim.py
loads the result unchanged:

    python offline/run_moe_fim.py --moe-weights checkpoints/qwen_moe_tpu.safetensors

Every batch is padded to --max-length so XLA compiles the step once.
"""

import argparse
import json
import os
from itertools import islice
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PJRT_DEVICE", "TPU")

import torch
from torch.nn import functional as F

from fim_training_state import FIMShards, checkpoint_identity
from qwen_sparse_mlp import SparseQwenAdapterMLP, install_sparse_mlps, moe_training_parameters
from run_moe_fim import DEFAULT_CHECKPOINT, FIM_TOKENS, HYBRID_ATTENTION_METADATA, hybrid_attention_config
from train_moe_router import fit_context


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, required=True, help="FIM JSONL file or directory of part-*.jsonl shards.")
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors file for routers and adapters.")
    parser.add_argument("--steps", type=int, default=1000, help="Total optimizer steps (all chips together).")
    parser.add_argument("--batch-size", type=int, default=4, help="Examples per chip per step.")
    parser.add_argument("--max-length", type=int, default=512, help="Tokens per example; longer context is trimmed.")
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--router-lr", type=float, default=1e-4)
    parser.add_argument("--expert-lr", type=float, default=1e-4)
    parser.add_argument("--attention-window", type=int,
                        help="Enable hybrid attention with this local window. Omit for normal Qwen attention.")
    parser.add_argument("--init-weights", type=Path,
                        help="Start from trained routers/adapters: a .safetensors or a CUDA .resume.pt from the laptop.")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save resumable state every N steps.")
    parser.add_argument("--resume", type=Path, help="Resume from a .resume.pt written by this script.")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.max_length, args.adapter_rank, args.log_every) < 1:
        parser.error("Steps, batch size, token limit, adapter rank and log interval must be positive.")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every cannot be negative.")
    if args.output.suffix != ".safetensors" or args.output.exists():
        parser.error("--output must be a new .safetensors file.")
    if args.resume and not args.resume.is_file():
        parser.error(f"Resume state not found: {args.resume}")
    if args.init_weights and not args.init_weights.is_file():
        parser.error(f"Initial weights not found: {args.init_weights}")
    if args.resume and args.init_weights:
        parser.error("Use either --resume or --init-weights, not both.")
    return args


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
    """Right-pad to a fixed shape. Causal attention never looks ahead, so real
    tokens cannot see the padding; padding and context carry label -100."""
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


def load_initial_weights(path, params, device):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        tensors = load_file(path)
    else:
        tensors = torch.load(path, map_location="cpu", weights_only=True)["parameters"]
    if tensors.keys() != params.keys() or any(tensors[n].shape != p.shape for n, p in params.items()):
        raise SystemExit("--init-weights does not match this model's routers and adapters "
                         "(check --adapter-rank and that the file came from --device cuda training).")
    with torch.no_grad():
        for name, parameter in params.items():
            parameter.copy_(tensors[name].to(device=device, dtype=parameter.dtype))


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(item) for item in value)
    return value


def save_resume(path, params, optimizer, step, cursor, run, master):
    """Only chip 0 writes. Every chip holds identical weights after the
    all-reduced update, so the others carry on without waiting (no collective)."""
    if not master:
        return
    print(f"Saving resume state at step {step}...", flush=True)
    state = to_cpu({
        "format": "xla-1", "run": run, "step": step, "cursor": cursor,
        "parameters": dict(params), "optimizer": optimizer.state_dict(),
    })
    temporary = path.with_name(path.name + ".partial")
    torch.save(state, temporary)
    os.replace(temporary, path)
    print(f"Saved resume state at step {step}: {path}", flush=True)


def worker(_index, args):
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    master = rank == 0
    torch.manual_seed(42)

    checkpoint = args.checkpoint.resolve()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    marker_ids = tokenizer.convert_tokens_to_ids(list(FIM_TOKENS))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    kwargs = {}
    if args.attention_window is not None:
        kwargs["config"] = hybrid_attention_config(checkpoint, args.attention_window)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="eager", **kwargs,
    )
    layers = len(model.model.layers)
    install_sparse_mlps(model, layer_indices=(layers - 2, layers - 1), adapter_rank=args.adapter_rank)
    model.requires_grad_(False)
    model.config.use_cache = False
    model.to(device).train()
    params = dict(moe_training_parameters(model))
    for parameter in params.values():
        parameter.requires_grad_(True)
    if world > 1:
        xm.broadcast_master_param(model)

    routers = [p for name, p in params.items() if ".router." in name]
    adapters = [p for name, p in params.items() if ".router." not in name]
    optimizer = torch.optim.AdamW(
        [{"params": routers, "lr": args.router_lr}, {"params": adapters, "lr": args.expert_lr}],
        weight_decay=0.0,
    )

    captured = []
    for module in model.modules():
        if isinstance(module, SparseQwenAdapterMLP):
            module.router.register_forward_hook(
                lambda _module, _inputs, logits, top_k=module.top_k: captured.append((logits, top_k))
            )

    shards = FIMShards(args.data)
    run = {
        "base": checkpoint_identity(checkpoint), "data": shards.identity, "device": "xla",
        "world": world, "batch_size": args.batch_size, "max_length": args.max_length,
        "adapter_rank": args.adapter_rank, "attention_window": args.attention_window,
    }
    step, cursor = 0, (0, 0, 0)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state.get("format") != "xla-1" or state["run"] != run:
            raise SystemExit("Resume state needs the same Base, data, chip count, batch size, "
                             "token limit, adapter rank and attention window.")
        with torch.no_grad():
            for name, parameter in params.items():
                parameter.copy_(state["parameters"][name].to(device))
        optimizer.load_state_dict(state["optimizer"])
        step, cursor = state["step"], tuple(state["cursor"])
    elif args.init_weights:
        load_initial_weights(args.init_weights, params, device)
    if step >= args.steps:
        raise SystemExit("--steps is a total target and must exceed the saved step.")

    per_step = world * args.batch_size
    resume_path = args.output.with_suffix(".resume.pt")
    if master:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Training on {world} TPU chip(s) from step {step}: {args.batch_size} examples per chip, "
              f"{per_step} per step, {args.max_length} tokens each. The first step compiles and takes a few minutes.",
              flush=True)

    rows = shards.rows(cursor)
    skipped = 0
    last_step, last_time = step, perf_counter()
    while step < args.steps:
        chunk = list(islice(rows, per_step))
        if len(chunk) < per_step:
            break
        encoded = []
        for _path, _line, raw, _cursor in chunk[rank * args.batch_size:(rank + 1) * args.batch_size]:
            try:
                encoded.append(encode(tokenizer, marker_ids, json.loads(raw), args.max_length))
            except (ValueError, KeyError, TypeError):
                encoded.append(None)
                skipped += 1
        cursor = chunk[-1][3]
        inputs, labels, real = (t.to(device) for t in make_batch(encoded, args.batch_size, args.max_length, pad_id))

        captured.clear()
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=inputs, use_cache=False).logits
        targets = labels[:, 1:]
        token_loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
            ignore_index=-100, reduction="sum",
        )
        fim_loss = token_loss / (targets != -100).sum().clamp(min=1)

        mask = real.reshape(-1, 1).float()
        tokens = mask.sum().clamp(min=1)
        balance_losses = []
        for scores, top_k in captured:
            scores = scores.float()
            probabilities = (scores.softmax(dim=-1) * mask).sum(dim=0) / tokens
            choices = scores.topk(top_k, dim=-1).indices
            picks = F.one_hot(choices, num_classes=scores.shape[-1]).float().sum(dim=1) / top_k
            shares = (picks * mask).sum(dim=0) / tokens
            balance_losses.append(scores.shape[-1] * (probabilities * shares).sum())
        balance_loss = torch.stack(balance_losses).mean()
        loss = fim_loss + 0.01 * balance_loss
        loss.backward()
        if world > 1:
            xm.reduce_gradients(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        optimizer.step()
        xm.mark_step()
        step += 1

        if master and (step == last_step + 1 and last_step == 0 or step % args.log_every == 0 or step == args.steps):
            now = perf_counter()
            print(json.dumps({
                "step": step,
                "examples_per_second": round((step - last_step) * per_step / (now - last_time), 2),
                "fim_loss": round(fim_loss.item(), 4),
                "balance_loss": round(balance_loss.item(), 4),
                "grad_norm": round(grad_norm.item(), 4),
                "skipped_examples_chip0": skipped,
            }), flush=True)
            last_step, last_time = step, now
        if args.checkpoint_every and step % args.checkpoint_every == 0:
            save_resume(resume_path, params, optimizer, step, cursor, run, master)

    if args.checkpoint_every and step % args.checkpoint_every:
        save_resume(resume_path, params, optimizer, step, cursor, run, master)
    xm.mark_step()
    weights = {name: parameter.detach().cpu().contiguous() for name, parameter in params.items()}
    if master:
        from safetensors.torch import save_file

        metadata = None
        if args.attention_window is not None:
            metadata = {HYBRID_ATTENTION_METADATA: str(args.attention_window)}
        temporary = args.output.with_suffix(".partial")
        save_file(weights, temporary, metadata=metadata)
        os.replace(temporary, args.output)
        print(f"Finished at step {step}. Saved routers and adapters to {args.output}", flush=True)
    xm.rendezvous("done")


def main():
    args = parse_args()
    import torch_xla.distributed.xla_multiprocessing as xmp

    xmp.spawn(worker, args=(args,))


if __name__ == "__main__":
    main()
