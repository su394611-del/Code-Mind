"""Train Qwen2.5-Coder's sparse routers and experts offline."""

import argparse
import json
import os
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

if os.name == "nt":
    import importlib.util
    import site
    import sys

    user_packages = Path(site.getusersitepackages())
    numpy_spec = importlib.util.find_spec("numpy")
    if numpy_spec and numpy_spec.origin and Path(numpy_spec.origin).parent == user_packages / "numpy":
        try:
            os.listdir(user_packages / "numpy" / "lib")
        except OSError as error:
            if error.winerror != 1392:
                raise
            # Load NumPy from the base environment. Torch still needs the user site.
            original_path = sys.path[:]
            try:
                sys.path[:] = [entry for entry in original_path if Path(entry) != user_packages]
                import numpy
            finally:
                sys.path[:] = original_path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from fim_training_state import FIMShards, checkpoint_identity, exclusive_run, load_resume, save_resume
from qwen_sparse_mlp import SparseQwenAdapterMLP, SparseQwenMLP, moe_training_parameters
from run_moe_fim import DEFAULT_CHECKPOINT, FIM_TOKENS, HYBRID_ATTENTION_METADATA, load_moe_model


def fit_context(ids, first_middle, marker_ids, max_length):
    suffix_marker = ids.index(marker_ids[1])
    left = ids[1:suffix_marker]
    right = ids[suffix_marker + 1:first_middle - 1]
    targets = ids[first_middle:]
    budget = max_length - len(targets) - len(marker_ids)
    if budget < 2:
        raise ValueError("The FIM target and markers leave no room for context at --max-length.")
    left_count = min(len(left), max(1, budget * 2 // 3))
    right_count = min(len(right), budget - left_count)
    left_count = min(len(left), budget - right_count)
    context = [
        marker_ids[0], *left[len(left) - left_count:], marker_ids[1],
        *right[:right_count], marker_ids[2],
    ]
    return context + targets, len(context)


class FIMRouterTrainer:
    """Fine-tune the routers and expert projections or adapters on code gaps."""

    def __init__(self, model, tokenizer, router_lr=1e-4, expert_lr=1e-5):
        self.model = model.train().requires_grad_(False)
        self.model.config.use_cache = False
        self.tokenizer = tokenizer
        self.marker_ids = tokenizer.convert_tokens_to_ids(list(FIM_TOKENS))
        self.parameters = dict(moe_training_parameters(model))
        routers = []
        projections = []
        for name, parameter in self.parameters.items():
            parameter.requires_grad_(True)
            (routers if ".router." in name else projections).append(parameter)
        if not routers or not projections:
            raise ValueError("Install the sparse MLPs before creating the trainer.")
        self.routers = routers
        self.sparse_modules = [
            module for module in model.modules() if isinstance(module, (SparseQwenMLP, SparseQwenAdapterMLP))
        ]
        self.fused = model.device.type == "cuda"
        self.skipped_steps = torch.zeros((), device=model.device)
        self.optimizer = torch.optim.AdamW([
            {"params": routers, "lr": router_lr},
            {"params": projections, "lr": expert_lr},
        ], weight_decay=0.0, foreach=False, fused=self.fused)

    def device_tensor(self, data):
        """Copy token ids to the model device without waiting for queued GPU work."""
        values = torch.tensor(data)
        if self.model.device.type != "cuda":
            return values
        return values.pin_memory().to(self.model.device, non_blocking=True)

    def encode_example(self, prefix, middle, suffix, max_length):
        if not all(isinstance(text, str) for text in (prefix, middle, suffix)) or not middle:
            raise ValueError("prefix, middle and suffix must be strings with a nonempty middle.")
        if any(token in text for text in (prefix, middle, suffix) for token in FIM_TOKENS):
            raise ValueError("Use plain code without embedded FIM markers.")

        pre, suf, mid = FIM_TOKENS
        prompt = f"{pre}{prefix}{suf}{suffix}{mid}{middle}"
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        first_middle_token = ids.index(self.marker_ids[2]) + 1
        if first_middle_token == len(ids):
            raise ValueError("The tokenizer produced no tokens for the middle.")
        ids.append(self.tokenizer.eos_token_id)
        if len(ids) > max_length:
            if self.model.device.type != "cuda":
                raise ValueError(f"Example has {len(ids)} tokens, above --max-length {max_length}.")
            ids, first_middle_token = fit_context(ids, first_middle_token, self.marker_ids, max_length)

        return ids, first_middle_token

    def train_step(self, prefix, middle, suffix, max_length=1024, *, report=True):
        return self.train_tokens(*self.encode_example(prefix, middle, suffix, max_length), report=report)

    def decoder_layers(self, hidden, start, stop, attention_mask=None):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        backbone = self.model.model
        config = backbone.config
        positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        rotary = backbone.rotary_emb(hidden, positions)
        # Positions here are always 0..n-1. Passing them to the mask builders only
        # makes Transformers check for packed sequences, which waits on the GPU.
        mask_args = dict(config=config, inputs_embeds=hidden, attention_mask=attention_mask,
                         past_key_values=None, position_ids=None)
        masks = {}
        for index in range(start, stop):
            layout = config.layer_types[index]
            if layout not in masks:
                make_mask = create_sliding_window_causal_mask if layout == "sliding_attention" else create_causal_mask
                masks[layout] = make_mask(**mask_args)
            hidden = backbone.layers[index](
                hidden, attention_mask=masks[layout], position_ids=positions,
                position_embeddings=rotary, use_cache=False,
            )
        return hidden

    @torch.no_grad()
    def frozen_prefixes(self, sequences):
        backbone = self.model.model
        lengths = [len(ids) for ids in sequences]
        width = max(lengths)
        padded = [ids + [self.tokenizer.eos_token_id] * (width - length)
                  for ids, length in zip(sequences, lengths, strict=True)]
        inputs = self.device_tensor(padded)
        # Padding follows each sequence and causal attention never looks ahead,
        # so real tokens cannot see it and no padding mask is needed.
        hidden = self.decoder_layers(backbone.embed_tokens(inputs), 0, len(backbone.layers) - 2)
        return [hidden[i:i+1, :length] for i, length in enumerate(lengths)]

    def train_tokens(self, ids, first_middle_token, *, report=True, prefix_hidden=None):
        inputs = self.device_tensor([ids])
        router_outputs = []
        handles = [
            module.router.register_forward_hook(
                lambda _module, _inputs, logits, top_k=module.top_k:
                router_outputs.append((logits, top_k))
            )
            for module in self.sparse_modules
        ]
        self.optimizer.zero_grad(set_to_none=True)
        try:
            if inputs.device.type == "cuda" or prefix_hidden is not None:
                positions = torch.arange(first_middle_token - 1, len(ids) - 1, device=inputs.device)
                if prefix_hidden is None:
                    logits = self.model(
                        input_ids=inputs, logits_to_keep=positions, use_cache=False,
                    ).logits
                else:
                    backbone = self.model.model
                    count = len(backbone.layers)
                    hidden = self.decoder_layers(prefix_hidden, count - 2, count)
                    logits = self.model.lm_head(backbone.norm(hidden).index_select(1, positions))
                fim_loss = F.cross_entropy(logits[0].float(), inputs[0, first_middle_token:])
            else:
                labels = inputs.clone()
                labels[:, :first_middle_token] = -100
                fim_loss = self.model(input_ids=inputs, labels=labels, use_cache=False).loss
        finally:
            for handle in handles:
                handle.remove()

        balance_losses = []
        assignment_shares = []
        for logits, top_k in router_outputs:
            scores = logits.float()
            probabilities = scores.softmax(dim=-1).mean(dim=0)
            choices = scores.topk(top_k, dim=-1).indices
            shares = F.one_hot(choices, num_classes=scores.shape[-1]).float().mean(dim=(0, 1))
            balance_losses.append(scores.shape[-1] * (probabilities * shares).sum())
            if report:
                assignment_shares.append(shares.tolist())

        balance_loss = torch.stack(balance_losses).mean()
        loss = fim_loss + 0.01 * balance_loss
        if not self.fused and not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        if report:
            router_grad = torch.stack([p.grad.detach().norm() for p in self.routers]).norm().item()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters.values(), 1.0,
                                                   error_if_nonfinite=not self.fused)
        if self.fused:
            # Checking finiteness on the host would stall the GPU every step.
            # The fused optimizer skips the whole update when found_inf is 1.
            skip = (~(torch.isfinite(loss) & torch.isfinite(grad_norm))).float()
            self.skipped_steps += skip
            self.optimizer.found_inf = skip
        self.optimizer.step()
        if not report:
            return None
        return {
            "fim_loss": fim_loss.item(),
            "balance_loss": balance_loss.item(),
            "router_grad_norm": router_grad,
            "skipped_steps": int(self.skipped_steps.item()),
            "expert_shares": assignment_shares,
        }

    def save(self, path, *, attention_window=None):
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            weights = {
                name: parameter.detach().cpu().contiguous()
                for name, parameter in self.parameters.items()
            }
            metadata = None
            if attention_window is not None:
                metadata = {HYBRID_ATTENTION_METADATA: str(attention_window)}
            save_file(weights, staged, metadata=metadata)
            staged.rename(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, required=True, help="FIM JSONL file or directory of part-*.jsonl shards.")
    parser.add_argument("--output", type=Path, required=True, help="Trained .safetensors file.")
    parser.add_argument("--steps", type=int, default=100, help="Maximum examples to train on.")
    parser.add_argument("--max-length", type=int, help="Token limit, defaults to 512 on CUDA and 1024 on CPU.")
    parser.add_argument("--prefix-batch-size", type=int, choices=(1, 2), default=1,
                        help="CUDA only. Batch pairs through the frozen layers and update adapters once per example.")
    parser.add_argument("--attention-window", type=int,
                        help="Enable hybrid attention with this local window. Omit for normal Qwen attention.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use CUDA for 4-bit Base weights and trainable expert adapters.")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save resumable state after this many steps. Zero disables it.")
    parser.add_argument("--resume", type=Path, help="Resume from a saved .resume.pt file.")
    parser.add_argument("--log-every", type=int, default=1, help="Print metrics every N steps.")
    args = parser.parse_args()
    if args.max_length is None:
        args.max_length = 512 if args.device == "cuda" else 1024
    if args.prefix_batch_size > 1 and args.device != "cuda":
        parser.error("--prefix-batch-size 2 requires --device cuda.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but PyTorch cannot access it.")
    if min(args.steps, args.max_length, args.log_every) < 1 or args.checkpoint_every < 0:
        parser.error("Steps, token limit, and log interval must be positive, and checkpoint interval cannot be negative.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_run(args.output.with_suffix(".lock")):
        train(args, parser)


def train(args, parser):
    if args.output.suffix != ".safetensors" or args.output.exists():
        parser.error("--output must be a new .safetensors file.")
    resume_output = args.output.with_suffix(".resume.pt")
    if args.checkpoint_every and resume_output.exists() and (
        args.resume is None or args.resume.resolve() != resume_output.resolve()
    ):
        parser.error(f"Resume with --resume {resume_output} or choose a new output.")
    if args.resume and not args.resume.is_file():
        parser.error(f"Resume state not found: {args.resume}")
    try:
        shards = FIMShards(args.data)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    torch.manual_seed(42)
    try:
        model, tokenizer = load_moe_model(
            args.checkpoint, dtype=torch.float32, device=args.device,
            attention_window=args.attention_window,
        )
    except ValueError as error:
        parser.error(str(error))
    expert_lr = 1e-4 if args.device == "cuda" else 1e-5
    trainer = FIMRouterTrainer(model, tokenizer, expert_lr=expert_lr)
    run = {
        "base": checkpoint_identity(args.checkpoint), "data": shards.identity,
        "device": args.device, "max_length": args.max_length,
    }
    if args.attention_window is not None:
        run["attention_layout"] = {HYBRID_ATTENTION_METADATA: args.attention_window}
    step, cursor = 0, (0, 0, 0)
    if args.resume:
        try:
            step, cursor = load_resume(args.resume, trainer, run)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    starting_step = step
    if step >= args.steps:
        parser.error("--steps is a total target and must exceed the saved step.")
    prefix_batch_size = args.prefix_batch_size
    if prefix_batch_size > 1:
        backbone = model.model
        if (model.config.attention_dropout != 0 or not hasattr(model.config, "layer_types")
                or any(p.requires_grad for layer in backbone.layers[:-2] for p in layer.parameters())):
            parser.error("Frozen-layer batching requires Qwen2 with a frozen prefix and zero attention dropout.")
    print(f"Training on {model.device.type} from step {step}. Frozen-layer batch size: {prefix_batch_size}.",
          flush=True)

    rows = shards.rows(cursor)
    last_report_step = step
    last_report_time = perf_counter()
    last_skipped = 0
    while step < args.steps:
        batch = list(islice(rows, min(prefix_batch_size, args.steps - step)))
        if not batch:
            break
        encoded = []
        for path, line_number, line, _ in batch:
            try:
                row = json.loads(line)
                encoded.append(trainer.encode_example(row["prefix"], row["middle"], row["suffix"],
                                                      args.max_length))
            except (ValueError, KeyError, TypeError) as error:
                parser.error(f"{path}, line {line_number}: {error}")
        prefixes = [None] * len(batch)
        if len(batch) > 1:
            try:
                prefixes = trainer.frozen_prefixes([ids for ids, _ in encoded])
            except torch.cuda.OutOfMemoryError:
                print("Frozen-layer batch did not fit; continuing with batch size 1.", flush=True)
                prefix_batch_size = 1

        for (path, line_number, _, cursor), tokens, prefix_hidden in zip(batch, encoded, prefixes, strict=True):
            next_step = step + 1
            report = next_step == starting_step + 1 or next_step % args.log_every == 0 or next_step == args.steps
            try:
                metrics = trainer.train_tokens(*tokens, report=report, prefix_hidden=prefix_hidden)
            except (ValueError, KeyError, TypeError) as error:
                parser.error(f"{path}, line {line_number}: {error}")
            step = next_step
            if report:
                now = perf_counter()
                rate = (step - last_report_step) / (now - last_report_time)
                print(json.dumps({"step": step, "examples_per_second": round(rate, 3), **metrics}), flush=True)
                if metrics["skipped_steps"] - last_skipped == step - last_report_step:
                    raise RuntimeError(f"Every step since step {last_report_step} had a non-finite loss or gradient.")
                last_report_step, last_report_time, last_skipped = step, now, metrics["skipped_steps"]
            if args.checkpoint_every and step % args.checkpoint_every == 0:
                save_resume(resume_output, trainer, step, cursor, run)
                print(f"Saved resume state at step {step}: {resume_output}", flush=True)
    if step == starting_step:
        parser.error("No training records remain from the current position.")
    if args.checkpoint_every and step % args.checkpoint_every:
        save_resume(resume_output, trainer, step, cursor, run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(args.output, attention_window=args.attention_window)
    print(f"Saved router and expert weights to {args.output}")


if __name__ == "__main__":
    main()
