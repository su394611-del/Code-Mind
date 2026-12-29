"""Local JSONL inference process for the VS Code inline completion provider."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys


protocol = sys.stdout


def send(message):
    protocol.write(json.dumps(message, ensure_ascii=True) + "\n")
    protocol.flush()


def main():
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "offline"))
    with redirect_stdout(sys.stderr):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        from run_moe_fim import FIM_TOKENS, STOP_TOKENS, load_moe_model, load_moe_weights

        model, tokenizer = load_moe_model(repo / "models/Qwen2.5-Coder-1.5B", device="cuda")
        load_moe_weights(model, repo / "checkpoints/qwen_moe_multilang_cuda.safetensors")
        vocab = tokenizer.get_vocab()
        fim_prefix, fim_suffix, fim_middle = (vocab[token] for token in FIM_TOKENS)
        stop_ids = sorted(vocab[token] for token in STOP_TOKENS if token in vocab)

    class EndOfLine(StoppingCriteria):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores, **kwargs):
            tail = tokenizer.decode(input_ids[0, self.start:].tolist(), skip_special_tokens=True)
            return "\n" in tail.lstrip("\r\n")

    send({"ready": True})
    for raw in sys.stdin:
        request_id = None
        try:
            request = json.loads(raw)
            request_id = request["id"]
            prefix = request["prefix"]
            suffix = request["suffix"]
            left = tokenizer.encode(prefix, add_special_tokens=False)[-640:]
            right = tokenizer.encode(suffix, add_special_tokens=False)[:320]
            tokens = [fim_prefix, *left, fim_suffix, *right, fim_middle]
            inputs = torch.tensor([tokens], device=model.device)
            with redirect_stdout(sys.stderr), torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    max_new_tokens=48, do_sample=False,
                    stopping_criteria=StoppingCriteriaList([EndOfLine(len(tokens))]),
                    eos_token_id=stop_ids, pad_token_id=tokenizer.eos_token_id,
                )[0, len(tokens):].tolist()
            if generated and generated[-1] in stop_ids:
                generated.pop()
            text = tokenizer.decode(generated, skip_special_tokens=True)
            completion = next((line for line in text.splitlines() if line.strip()), "")
            if not prefix.rsplit("\n", 1)[-1].strip():
                completion = completion.lstrip()
            send({"id": request_id, "completion": completion.rstrip()})
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            send({"id": request_id, "error": str(error)})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        send({"fatal": str(error)})
        raise
