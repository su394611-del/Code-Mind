"""Run Qwen2.5-Coder Base with sparse MLPs and local PyTorch weights."""

import argparse
import sys
from pathlib import Path

from run_fim import DEMO, MARKER


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-Coder-1.5B"
)
FIM_TOKENS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
STOP_TOKENS = (
    "<|endoftext|>", "<|im_end|>", *FIM_TOKENS, "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>",
)


HYBRID_ATTENTION_METADATA = "qwen2_hybrid_attention_v1_window"
FULL_ATTENTION_INTERVAL = 4


def cuda_compute_dtype():
    """Prefer native bf16; otherwise use fp16 only where it beats fp32.

    GTX 16-series GPUs accept fp16 but run its matrix products several times
    slower than fp32, so a short timing decides instead of the capability flags.
    """
    from time import perf_counter

    import torch

    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    activations = torch.randn(384, 1536, device="cuda")
    weights = torch.randn(4096, 1536, device="cuda")
    timings = {}
    for dtype in (torch.float16, torch.float32):
        a, w = activations.to(dtype), weights.to(dtype)
        torch.nn.functional.linear(a, w)
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(10):
            torch.nn.functional.linear(a, w)
        torch.cuda.synchronize()
        timings[dtype] = perf_counter() - start
    return min(timings, key=timings.get)


def hybrid_attention_config(checkpoint, window):
    from transformers import AutoConfig

    if window < 1:
        raise ValueError("--attention-window must be positive.")
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type != "qwen2" or not hasattr(config, "layer_types"):
        raise ValueError("Hybrid attention requires a Qwen2 checkpoint and a Transformers version supporting Qwen2 layer_types.")
    if config.num_hidden_layers < 2 or window >= config.max_position_embeddings:
        raise ValueError("Hybrid attention needs at least two layers and a window smaller than the model context limit.")

    config.use_sliding_window = True
    config.sliding_window = window
    config.layer_types = [
        "full_attention"
        if layer % FULL_ATTENTION_INTERVAL == 0 or layer == config.num_hidden_layers
        else "sliding_attention"
        for layer in range(1, config.num_hidden_layers + 1)
    ]
    return config


def load_moe_model(checkpoint, *, dtype="auto", device="cpu", attention_window=None):
    checkpoint = Path(checkpoint).resolve()
    checkpoint_files = ("config.json", "tokenizer.json")
    if (
        not all((checkpoint / name).is_file() for name in checkpoint_files)
        or not any(checkpoint.glob("*.safetensors"))
    ):
        raise ValueError(f"Local Base checkpoint, tokenizer, or safetensors missing: {checkpoint}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qwen_sparse_mlp import install_sparse_mlps

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    vocabulary = tokenizer.get_vocab()
    if any(token not in vocabulary for token in FIM_TOKENS):
        raise ValueError("The local tokenizer is missing Qwen's FIM tokens.")

    kwargs = {}
    if attention_window is not None:
        kwargs["config"] = hybrid_attention_config(checkpoint, attention_window)
    adapter_rank = None
    if device == "cuda":
        import torch
        from transformers import BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested, but PyTorch cannot access it.")
        dtype = cuda_compute_dtype()
        kwargs.update({
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
            ),
        })
        adapter_rank = 8

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype=dtype, **kwargs,
    ).eval()
    if model.config.model_type != "qwen2" or len(model.model.layers) < 2:
        raise ValueError("Expected a Qwen2 causal language model with at least two layers.")
    layer_count = len(model.model.layers)
    install_sparse_mlps(
        model, layer_indices=(layer_count - 2, layer_count - 1), adapter_rank=adapter_rank,
    )
    if device == "cuda" and any(p.device.type != "cuda" for p in model.parameters()):
        raise ValueError("The Base model or MoE weights were not placed entirely on CUDA.")

    return model, tokenizer


def saved_attention_window(checkpoint):
    value = (checkpoint.metadata() or {}).get(HYBRID_ATTENTION_METADATA)
    if value is None:
        return None
    try:
        window = int(value)
    except ValueError:
        raise ValueError("Invalid hybrid attention window in the MoE checkpoint.") from None
    if window < 1:
        raise ValueError("Invalid hybrid attention window in the MoE checkpoint.")
    return window


def load_moe_weights(model, path):
    from safetensors import safe_open

    from qwen_sparse_mlp import moe_training_parameters

    with safe_open(path, framework="pt") as checkpoint:
        window = saved_attention_window(checkpoint)
        if window is not None and getattr(model.config, "sliding_window", None) != window:
            raise ValueError(f"These MoE weights require hybrid attention with a {window}-token window.")
        tensors = {name: checkpoint.get_tensor(name) for name in checkpoint.keys()}
    expected = dict(moe_training_parameters(model))
    if tensors.keys() != expected.keys() or any(
        tensors[name].shape != parameter.shape for name, parameter in expected.items()
    ):
        raise ValueError("MoE weights do not match this model's routers and expert projections.")
    model.load_state_dict(tensors, strict=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="Local Base checkpoint directory with tokenizer and safetensors.",
    )
    parser.add_argument(
        "--moe-weights", type=Path, help="Trained router and expert safetensors.",
    )
    parser.add_argument(
        "--attention-window", type=int,
        help="Enable hybrid attention with this local window. Defaults to the layout saved in MoE weights, or normal Qwen attention.",
    )
    parser.add_argument(
        "source", type=Path, nargs="?",
        help=f"UTF-8 code file containing one {MARKER} marker. Omit for the demo.",
    )
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8") if args.source else DEMO
    if source.count(MARKER) != 1:
        parser.error(f"The input must contain exactly one {MARKER} marker.")
    prefix, suffix = source.split(MARKER)

    import torch

    try:
        dtype = "auto"
        device = "cpu"
        attention_window = args.attention_window
        if args.moe_weights is not None:
            from safetensors import safe_open

            dtype = torch.float32
            with safe_open(args.moe_weights, framework="pt") as checkpoint:
                if any(".mlp.adapters." in name for name in checkpoint.keys()):
                    device = "cuda"
                trained_window = saved_attention_window(checkpoint)
            if trained_window is not None:
                if attention_window is not None and attention_window != trained_window:
                    raise ValueError(f"These MoE weights require --attention-window {trained_window}.")
                attention_window = trained_window
        model, tokenizer = load_moe_model(
            args.checkpoint, dtype=dtype, device=device, attention_window=attention_window,
        )
        if args.moe_weights is not None:
            load_moe_weights(model, args.moe_weights)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    vocabulary = tokenizer.get_vocab()
    fim_prefix, fim_suffix, fim_middle = FIM_TOKENS
    prompt = f"{fim_prefix}{prefix}{fim_suffix}{suffix}{fim_middle}"
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = inputs.to(model.device)
    stop_ids = {vocabulary[token] for token in STOP_TOKENS if token in vocabulary}
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=128, do_sample=False,
            eos_token_id=sorted(stop_ids), pad_token_id=tokenizer.eos_token_id,
        )
    middle = output[0, inputs["input_ids"].shape[1]:].tolist()
    if middle and middle[-1] in stop_ids:
        middle.pop()
    completion = tokenizer.decode(middle, skip_special_tokens=True)
    sys.stdout.buffer.write(completion.encode("utf-8"))


if __name__ == "__main__":
    main()
