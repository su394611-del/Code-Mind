"""CodeMind inference worker for the VS Code extension.

Started by extension.js with the user's Python. Loads CodeMind once, then answers
one JSON request per line on stdin with one JSON reply per line on stdout:

    -> {"id": 7, "prefix": "...code before the cursor...", "suffix": "...after...",
        "max_new_tokens": 64, "multiline": false}
    <- {"id": 7, "completion": "...", "ms": 412}

Other messages: {"ready": true, "model": ..., "device": ..., "precision": ...} once the
model is loaded, {"error": "..."} for a failed request, {"fatal": "..."} if loading fails.
Everything else (library logs, warnings) goes to stderr, which the extension shows in
its output channel. Code is never sent anywhere: the model runs in this process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import redirect_stdout

PROTOCOL = sys.stdout
FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"
STOP_TOKENS = ["<|endoftext|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>",
               FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE, "<|im_end|>"]


def send(message: dict) -> None:
    PROTOCOL.write(json.dumps(message, ensure_ascii=True) + "\n")
    PROTOCOL.flush()


def load(model_path: str, device: str, quantization: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("codemind.device is 'cuda' but PyTorch cannot see a CUDA GPU.")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    kwargs: dict = {}
    precision = "float32"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs.update(dtype=dtype, device_map={"": 0})
        precision = str(dtype).replace("torch.", "")
        if quantization == "4bit":
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
                precision = "4-bit NF4"
            except ImportError:
                print("bitsandbytes is not installed: loading 16-bit weights instead of 4-bit "
                      "(pip install bitsandbytes for lower GPU memory).", file=sys.stderr)
    else:
        kwargs.update(dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    vocab = tokenizer.get_vocab()
    missing = [t for t in (FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE) if t not in vocab]
    if missing:
        raise RuntimeError(f"The tokenizer has no fill-in-the-middle tokens {missing}; is this a CodeMind model?")
    return model, tokenizer, device, precision


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--quantization", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--prefix-tokens", type=int, default=1024)
    ap.add_argument("--suffix-tokens", type=int, default=512)
    args = ap.parse_args()

    with redirect_stdout(sys.stderr):           # keep library prints off the protocol stream
        import torch
        model, tok, device, precision = load(args.model, args.device, args.quantization)
        vocab = tok.get_vocab()
        ids = [vocab[FIM_PREFIX], vocab[FIM_SUFFIX], vocab[FIM_MIDDLE]]
        stop_ids = sorted({vocab[t] for t in STOP_TOKENS if t in vocab})
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[0]
    send({"ready": True, "model": args.model, "device": device, "precision": precision})

    for raw in sys.stdin:
        request_id = None
        try:
            request = json.loads(raw)
            request_id = request["id"]
            prefix, suffix = request["prefix"], request.get("suffix", "")
            multiline = bool(request.get("multiline", False))
            max_new = max(1, min(int(request.get("max_new_tokens", 64)), 512))
            t0 = time.time()
            left = tok.encode(prefix, add_special_tokens=False)[-args.prefix_tokens:]
            right = tok.encode(suffix, add_special_tokens=False)[:args.suffix_tokens]
            prompt = [ids[0], *left, ids[1], *right, ids[2]]
            inputs = torch.tensor([prompt], device=model.device)
            criteria = None
            if not multiline:
                from transformers import StoppingCriteria, StoppingCriteriaList

                class EndOfLine(StoppingCriteria):
                    """Stop once a newline follows some real text."""
                    def __call__(self, input_ids, scores, **kwargs):
                        text = tok.decode(input_ids[0, len(prompt):].tolist(), skip_special_tokens=True)
                        return "\n" in text.lstrip("\r\n")
                criteria = StoppingCriteriaList([EndOfLine()])
            with redirect_stdout(sys.stderr), torch.no_grad():
                out = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                     max_new_tokens=max_new, do_sample=False,
                                     stopping_criteria=criteria, eos_token_id=stop_ids,
                                     pad_token_id=pad_id)[0, len(prompt):].tolist()
            while out and out[-1] in stop_ids:
                out.pop()
            text = tok.decode(out, skip_special_tokens=True)
            for t in STOP_TOKENS:                  # FIM markers are not all flagged special
                text = text.replace(t, "")
            if multiline:
                completion = text.rstrip()
            else:
                completion = next((line for line in text.splitlines() if line.strip()), "").rstrip()
            line_before = prefix.rsplit("\n", 1)[-1]
            if line_before and not line_before.strip():
                # The cursor already sits after indentation: drop the model's own indentation
                # on the first line so it is not inserted twice.
                completion = completion.lstrip(" \t")
            send({"id": request_id, "completion": completion, "ms": round((time.time() - t0) * 1000)})
        except Exception as error:  # noqa: BLE001 — report and keep serving
            send({"id": request_id, "error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001
        send({"fatal": f"{type(error).__name__}: {error}"})
        raise
