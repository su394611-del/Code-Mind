"""Benchmark CodeMind against the original Qwen2.5-Coder-1.5B on code generation.

Runs on the laptop (CUDA or CPU), using the data shipped in qwencoder-eval/base:

  humaneval  HumanEval (164 tasks): write a function from its signature + docstring.
             Scored like EvalPlus: outputs compared with the reference solution's on the
             original inputs (HumanEval) and with the extra inputs added (HumanEval+).
  mbpp       MBPP+ (399 tasks): write a function from a one-line description + example assert.
             Scored the same way (MBPP, MBPP+).
  fim        HumanEval single-line fill-in-the-middle (Python/Java/JavaScript, 4,792 holes):
             the model sees the code before and after a missing line and must write that line.
             Scored like Qwen's own script: exact match of the line, and edit similarity.

Greedy decoding, one sample per task, same prompts and stop words as Qwen's EvalPlus setup,
so the original model's HumanEval/MBPP numbers can be checked against Qwen's published ones.

Examples (run from the Qwen2.5-Coder folder):
  python offline/eval_codegen.py --limit 10                 # quick check, both models, every benchmark
  python offline/eval_codegen.py                            # full run, both models (several hours)
  python offline/eval_codegen.py --models codemind --benchmarks humaneval mbpp
  python offline/eval_codegen.py --summary                  # only print the table from saved results

Generations are saved as they are made, so an interrupted run continues where it stopped.
Generated code is executed in separate Python processes with a time limit, as all
HumanEval-style benchmarks do; run it on a machine where that is acceptable.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_DATA = REPO / "qwencoder-eval" / "base"
HUMANEVAL_FILE = EVAL_DATA / "eval_cache" / "evalplus" / "HumanEvalPlus-v0.1.9.jsonl"
MBPP_FILE = EVAL_DATA / "eval_cache" / "evalplus" / "MbppPlus-v0.1.0.jsonl"
FIM_FILE = EVAL_DATA / "benchmarks" / "fim-bench" / "hm_fim" / "data" / "fim_singleline.jsonl"
PUBLISHED_FILE = EVAL_DATA / "outptus" / "qwen2.5-coder" / "1.5b-base" / "all_results.json"

DEFAULT_MODELS = {
    "codemind": REPO.parent / "codemind" / "checkpoints" / "codemind_sft" / "final",
    "qwen-base": REPO / "models" / "Qwen2.5-Coder-1.5B",
}

# Stop words from qwencoder-eval/base/benchmarks/evalplus/model.py (direct completion).
EOS = ["<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint("]
EXTRA_EOS = {
    "humaneval": ["\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "],
    "mbpp": ['\n"""', "\nassert"],
}
# Qwen's HumanEval-FIM settings (hm_fim/humaneval_fim.py, fim-bench/utils.py).
FIM_GEN_LENGTH, FIM_MAX_SEQ, FIM_RIGHT_CONTEXT = 64, 2048, 512
FIM_LANG_NAMES = {"py": "Python", "java": "Java", "js": "JavaScript"}

PASS_MARK = "__CODEMIND_EVAL_PASS__"


# ----------------------------------------------------------------------------- data

def read_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def load_tasks(benchmark, limit, fim_langs):
    if benchmark == "humaneval":
        return read_jsonl(HUMANEVAL_FILE, limit)
    if benchmark == "mbpp":
        return read_jsonl(MBPP_FILE, limit)
    rows = [row for row in read_jsonl(FIM_FILE) if row["language"] in fim_langs]
    for row in rows:
        row["task_id"] = row["name"]
    if limit:  # keep the language mix: first N of each language
        kept, seen = [], {}
        for row in rows:
            seen[row["language"]] = seen.get(row["language"], 0) + 1
            if seen[row["language"]] <= limit:
                kept.append(row)
        rows = kept
    return rows


# ---------------------------------------------------------------------------- model

def load_model(name, path, device, four_bit):
    """Load the original Qwen checkpoint, or CodeMind (plain Qwen2 export + routers/adapters)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_moe_fim import cuda_compute_dtype, load_moe_weights, saved_attention_window

    path = Path(path)
    base_dir = path / "base" if (path / "base" / "config.json").is_file() else path
    moe_file = path / "moe.safetensors"
    if not (base_dir / "config.json").is_file():
        raise SystemExit(f"{name}: no config.json in {base_dir}. Pass --{name}-dir.")

    config = AutoConfig.from_pretrained(base_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    kwargs = {"config": config}
    if device == "cuda":
        dtype = cuda_compute_dtype()
        kwargs["device_map"] = {"": 0}
        if four_bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
            )
    else:
        dtype = torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, local_files_only=True, use_safetensors=True, dtype=dtype, **kwargs,
    ).eval()

    note = "plain Qwen2"
    if moe_file.is_file():
        from safetensors import safe_open
        from qwen_sparse_mlp import install_sparse_mlps

        with safe_open(moe_file, framework="pt") as checkpoint:
            adapters = any(".mlp.adapters." in key for key in checkpoint.keys())
            rank = None
            if adapters:
                rank = checkpoint.get_slice(next(k for k in checkpoint.keys() if k.endswith("adapters.0.0.weight"))).get_shape()[0]
            window = saved_attention_window(checkpoint)
        if window is not None and getattr(config, "sliding_window", None) != window:
            raise SystemExit(f"{name}: moe.safetensors needs a {window}-token attention window, "
                             f"but {base_dir / 'config.json'} has {getattr(config, 'sliding_window', None)}.")
        layers = len(model.model.layers)
        install_sparse_mlps(model, layer_indices=(layers - 2, layers - 1), adapter_rank=rank)
        if device == "cuda":
            model.to("cuda")
        load_moe_weights(model, moe_file)
        model.eval()
        note = f"Qwen2 + routed adapters (rank {rank}) in layers {layers - 2}-{layers - 1}"
    if getattr(config, "use_sliding_window", False):
        note += f", hybrid attention (window {config.sliding_window})"
    precision = "4-bit NF4" if device == "cuda" and four_bit else str(dtype).replace("torch.", "")
    print(f"[{name}] {base_dir}: {note}; {device}, {precision}", flush=True)
    return model, tokenizer, f"{note}; {device} {precision}"


class StopOnText:
    """Stop generation once the decoded continuation satisfies `done(text)`."""

    def __init__(self, tokenizer, prompt_length, done):
        self.tokenizer, self.prompt_length, self.done = tokenizer, prompt_length, done

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        text = self.tokenizer.decode(input_ids[0, self.prompt_length:], skip_special_tokens=False)
        return torch.tensor([self.done(text)], device=input_ids.device)


def generate(model, tokenizer, prompt, max_new_tokens, done):
    import torch
    from transformers import StoppingCriteriaList

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_moe_fim import STOP_TOKENS

    vocabulary = tokenizer.get_vocab()
    stop_ids = sorted({vocabulary[token] for token in STOP_TOKENS if token in vocabulary})
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    length = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=stop_ids, pad_token_id=tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([StopOnText(tokenizer, length, done)]),
        )
    new_tokens = output[0, length:].tolist()
    if new_tokens and new_tokens[-1] in stop_ids:  # drop the end/FIM token that stopped generation
        new_tokens.pop()
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def cut_at_stops(text, stops):
    cut = len(text)
    for stop in stops:
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


def fim_line(text):
    """Qwen's rule: the answer is the first line, or the second if the output starts with a newline."""
    if text.startswith("\n") or text.startswith(" \n"):
        lines = text.split("\n")
        return lines[1] if len(lines) > 1 else ""
    return text.split("\n")[0]


def fim_line_done(text):
    rest = text[1:] if text.startswith("\n") else text[2:] if text.startswith(" \n") else text
    return "\n" in rest


def build_prompt(benchmark, task, tokenizer):
    if benchmark in ("humaneval", "mbpp"):
        return task["prompt"].strip() + "\n"
    prefix_token, suffix_token, middle_token = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"
    left_budget = FIM_MAX_SEQ - FIM_GEN_LENGTH - FIM_RIGHT_CONTEXT
    left = tokenizer.decode(tokenizer.encode(task["prompt"])[-left_budget:])
    right = tokenizer.decode(tokenizer.encode(task["suffix"])[:FIM_RIGHT_CONTEXT])
    return f"{prefix_token}{left}{suffix_token}{right}{middle_token}"


def run_generation(name, model_info, benchmark, tasks, out_dir, max_new_tokens):
    model, tokenizer, _ = model_info
    gen_file = out_dir / f"{benchmark}_generations.jsonl"
    done = {row["task_id"]: row for row in read_jsonl(gen_file)} if gen_file.is_file() else {}
    todo = [task for task in tasks if task["task_id"] not in done]
    if todo:
        print(f"[{name}] {benchmark}: generating {len(todo)} of {len(tasks)} tasks", flush=True)
    stops = EOS + EXTRA_EOS.get(benchmark, [])
    start = time.time()
    with open(gen_file, "a", encoding="utf-8") as handle:
        for index, task in enumerate(todo, 1):
            prompt = build_prompt(benchmark, task, tokenizer)
            if benchmark == "fim":
                raw = generate(model, tokenizer, prompt, FIM_GEN_LENGTH, fim_line_done)
                row = {"task_id": task["task_id"], "language": task["language"], "raw": raw,
                       "line": fim_line(raw)}
            else:
                raw = generate(model, tokenizer, prompt, max_new_tokens,
                               lambda text: any(stop in text for stop in stops))
                row = {"task_id": task["task_id"], "solution": prompt + cut_at_stops(raw, stops)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            done[task["task_id"]] = row
            if index % 10 == 0 or index == len(todo):
                rate = (time.time() - start) / index
                left = (len(todo) - index) * rate
                print(f"[{name}] {benchmark}: {index}/{len(todo)}  {rate:.1f}s/task  "
                      f"about {left / 60:.0f} min left", flush=True)
    return [done[task["task_id"]] for task in tasks]


# ------------------------------------------------------------------------ execution

# Runs inside a fresh Python process; reads one job as JSON on stdin and prints PASS_MARK
# only if every input passes. The comparison rules (input conversion for MBPP, float
# tolerance, special oracles) follow EvalPlus 0.3.1 (evalplus/eval/__init__.py,
# evalplus/data/mbpp.py, evalplus/eval/_special_oracle.py; Apache-2.0).
PLUS_RUNNER = r"""
import copy, json, math, sys
job = json.loads(sys.stdin.read())
dataset, entry_point, atol0 = job["dataset"], job["entry_point"], job["atol"]

def mbpp_deserialize_inputs(task_id, inputs):
    task_id = int(task_id.split("/")[-1])
    if task_id in [2, 116, 132, 143, 222, 261, 273, 394, 399, 421, 424, 429, 470, 560, 579,
                   596, 616, 630, 726, 740, 744, 809]:
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if task_id in [63, 64, 70, 94, 120, 237, 272, 299, 400, 409, 417, 438, 473, 614, 780]:
        return [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
    if task_id in [75, 413, 444, 753]:
        return [[[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs]
    if task_id in (106, 750):
        return [[inp[0]] + [tuple(inp[1])] for inp in inputs]
    if task_id == 115:
        return [[[set(item) if isinstance(item, list) and len(item) else {} for item in inp[0]]]
                for inp in inputs]
    if task_id == 124:
        return [(float(inp[0]), complex(inp[1])) for inp in inputs]
    if task_id in [250, 405, 446, 617, 720, 763, 808]:
        return [[tuple(inp[0])] + [inp[1]] for inp in inputs]
    if task_id in [259, 401, 445]:
        inputs = [[[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if task_id == 278:
        inputs = [[[tuple(item) if isinstance(item, list) else item for item in inp[0]]]
                  for inp in inputs]
        return [[tuple(lst) for lst in inp] for inp in inputs]
    if task_id == 307:
        return [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]
    if task_id == 722:
        return [[{key: tuple(value) for key, value in inp[0].items()}] + inp[1:] for inp in inputs]
    if task_id == 252:
        return [[complex(inp[0])] for inp in inputs]
    if task_id in [580, 615, 791]:
        def to_tuple(inp):
            return tuple(to_tuple(item) for item in inp) if isinstance(inp, list) else inp
        return [to_tuple(inp) for inp in inputs]
    return inputs

NOT_NONE = ["check_str", "text_match_three", "text_starta_endb"]
SET_EQ = ["similar_elements", "find_char_long", "common_in_nested_lists", "extract_singly",
          "larg_nnum", "intersection_array", "find_dissimilar", "Diff"]

def _surface_Area(base_edge, height):
    slant_height = math.sqrt((base_edge / 2) ** 2 + height ** 2)
    return round(base_edge ** 2 + 4 * (base_edge * slant_height) / 2)

def _digit_distance_nums(num1, num2):
    a, b = str(num1), str(num2)
    n = max(len(a), len(b))
    return sum(abs(int(x) - int(y)) for x, y in zip(a.zfill(n), b.zfill(n)))

def _poly(xs, x):
    return sum(coeff * math.pow(x, i) for i, coeff in enumerate(xs))

def is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    try:
        import numpy as np
        if isinstance(x, np.ndarray):
            return x.dtype in (np.float64, np.float32)
    except ImportError:
        pass
    return False

inputs = job["inputs"]
if dataset == "mbpp":
    inputs = mbpp_deserialize_inputs(job["task_id"], inputs)

ref_ns = {}
exec(job["reference"], ref_ns)
expected = [ref_ns[entry_point](*copy.deepcopy(inp)) for inp in inputs]
if dataset == "mbpp" and entry_point in NOT_NONE:
    expected = [value is not None for value in expected]

cand_ns = {}
exec(job["solution"], cand_ns)
fn = cand_ns[entry_point]
for inp, exp in zip(inputs, expected):
    atol = atol0
    out = fn(*copy.deepcopy(inp))
    exact_match = out == exp
    if dataset == "mbpp":
        if entry_point == "are_equivalent":
            exact_match = True
        elif entry_point == "sum_div":
            exact_match = exact_match or out == 0
        elif entry_point == "surface_Area":
            exact_match = exact_match or abs(out - _surface_Area(*inp)) <= atol
        elif entry_point == "digit_distance_nums":
            exact_match = exact_match or out == _digit_distance_nums(*inp)
        elif entry_point in SET_EQ:
            exact_match = set(out) == set(exp)
        elif entry_point in NOT_NONE:
            exact_match = out == exp if isinstance(out, bool) else exp == (out is not None)
    if dataset == "humaneval" and entry_point == "find_zero":
        assert abs(_poly(*inp, out)) <= atol
        continue
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if not exact_match and atol != 0:
        import numpy as np
        assert type(out) == type(exp)
        if isinstance(exp, (list, tuple)):
            assert len(out) == len(exp)
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
print("__PASS_MARK__")
""".replace("__PASS_MARK__", PASS_MARK)


def run_python(program, stdin_text, timeout):
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "job.py"
        script.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(script)], input=stdin_text, capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=folder,
            )
        except subprocess.TimeoutExpired:
            return False
    return result.returncode == 0 and PASS_MARK in result.stdout


def check_task(benchmark, task, solution):
    """EvalPlus scoring: compare the candidate's outputs with the reference solution's on the
    benchmark inputs. 'base' = original inputs, 'plus' = base + extra EvalPlus inputs
    (a plus pass needs the base inputs to pass too, as EvalPlus reports it)."""
    job = {"dataset": benchmark, "task_id": task["task_id"], "entry_point": task["entry_point"],
           "reference": task["prompt"] + task["canonical_solution"], "solution": solution,
           "atol": task.get("atol", 0) or 0, "inputs": list(task["base_input"] or [])}
    base_ok = run_python(PLUS_RUNNER, json.dumps(job), timeout=30)
    plus_ok = False
    if base_ok:
        job["inputs"] = job["inputs"] + list(task["plus_input"] or [])
        plus_ok = run_python(PLUS_RUNNER, json.dumps(job), timeout=120)
    return base_ok, plus_ok


def score_execution(name, benchmark, tasks, generations, out_dir, workers):
    print(f"[{name}] {benchmark}: running tests on {len(tasks)} solutions...", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda pair: check_task(benchmark, *pair),
                                [(task, gen["solution"]) for task, gen in zip(tasks, generations)]))
    details = [{"task_id": task["task_id"], "base": b, "plus": p} for task, (b, p) in zip(tasks, results)]
    (out_dir / f"{benchmark}_details.json").write_text(json.dumps(details, indent=1), encoding="utf-8")
    count = len(results)
    label = "HumanEval" if benchmark == "humaneval" else "MBPP"
    return {label: round(100 * sum(b for b, _ in results) / count, 1),
            f"{label}+": round(100 * sum(p for _, p in results) / count, 1), f"{label} tasks": count}


def edit_similarity(a, b):
    try:
        from rapidfuzz import fuzz
        return fuzz.ratio(a, b)
    except ImportError:
        try:
            from fuzzywuzzy import fuzz
            return fuzz.ratio(a, b)
        except ImportError:
            from difflib import SequenceMatcher
            return 100 * SequenceMatcher(None, a, b).ratio()


def score_fim(tasks, generations):
    per_lang = {}
    for task, gen in zip(tasks, generations):
        stats = per_lang.setdefault(task["language"], [0, 0, 0.0])
        answer, truth = gen["line"].strip(), task["canonical_solution"].strip()
        stats[0] += 1
        stats[1] += answer == truth
        stats[2] += edit_similarity(answer, truth)
    scores, total = {}, [0, 0, 0.0]
    for lang, (count, exact, similarity) in sorted(per_lang.items()):
        label = FIM_LANG_NAMES.get(lang, lang)
        scores[f"FIM {label} EM"] = round(100 * exact / count, 1)
        scores[f"FIM {label} ES"] = round(similarity / count, 1)
        total = [total[0] + count, total[1] + exact, total[2] + similarity]
    scores["FIM all EM"] = round(100 * total[1] / total[0], 1)
    scores["FIM all ES"] = round(total[2] / total[0], 1)
    scores["FIM tasks"] = total[0]
    return scores


# -------------------------------------------------------------------------- summary

ROWS = ["HumanEval", "HumanEval+", "MBPP", "MBPP+", "FIM Python EM", "FIM Java EM",
        "FIM JavaScript EM", "FIM all EM", "FIM all ES"]


def print_summary(output_dir):
    columns = {}
    for result_file in sorted(Path(output_dir).glob("*/results.json")):
        data = json.loads(result_file.read_text(encoding="utf-8"))
        columns[result_file.parent.name] = data
    if PUBLISHED_FILE.is_file():
        published = json.loads(PUBLISHED_FILE.read_text(encoding="utf-8"))["EvalPlus"]
        columns["Qwen published (1.5B)"] = {"scores": published, "limit": None}
    if not columns:
        print("No results yet.")
        return
    names = list(columns)
    width = max(len(n) for n in names) + 2
    print("\n" + "Benchmark".ljust(20) + "".join(n.rjust(width) for n in names))
    for row in ROWS:
        cells = []
        for n in names:
            value = columns[n]["scores"].get(row)
            cells.append(("-" if value is None else f"{value:.1f}").rjust(width))
        if any(c.strip() != "-" for c in cells):
            print(row.ljust(20) + "".join(cells))
    limited = [n for n in names if columns[n].get("limit")]
    if limited:
        print(f"\nNote: {', '.join(limited)} ran with --limit, so those numbers cover only part of each benchmark.")
    print("HumanEval/MBPP: % of tasks solved (pass@1, greedy), EvalPlus-style; '+' adds the extra EvalPlus inputs.")
    print("FIM: EM = % of missing lines reproduced exactly; ES = average edit similarity (0-100).")


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=list(DEFAULT_MODELS))
    parser.add_argument("--codemind-dir", type=Path, default=DEFAULT_MODELS["codemind"],
                        help="Folder with base/ and moe.safetensors (the SFT 'final' export).")
    parser.add_argument("--qwen-base-dir", type=Path, default=DEFAULT_MODELS["qwen-base"])
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval", "mbpp", "fim"],
                        choices=["humaneval", "mbpp", "fim"])
    parser.add_argument("--fim-langs", nargs="+", default=["py", "java", "js"], choices=["py", "java", "js"])
    parser.add_argument("--limit", type=int, help="Only the first N tasks of each benchmark (per language for FIM).")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--no-4bit", action="store_true", help="On CUDA, load full 16-bit weights instead of 4-bit.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="Parallel test processes.")
    parser.add_argument("--output-dir", type=Path, default=REPO / "eval_results")
    parser.add_argument("--summary", action="store_true", help="Only print the results table.")
    args = parser.parse_args()

    if args.summary:
        print_summary(args.output_dir)
        return
    for needed in (HUMANEVAL_FILE, MBPP_FILE, FIM_FILE):
        if not needed.is_file():
            raise SystemExit(f"Benchmark data missing: {needed}")

    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = {"codemind": args.codemind_dir, "qwen-base": args.qwen_base_dir}

    for name in args.models:
        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        result_file = out_dir / "results.json"
        previous = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else {}
        if previous.get("limit") != args.limit:
            if previous:
                print(f"[{name}] --limit changed; starting this model's results over.")
            for old in out_dir.glob("*"):
                old.unlink()
            previous = {}
        scores = previous.get("scores", {})
        model_info = load_model(name, paths[name], device, four_bit=not args.no_4bit)
        for benchmark in args.benchmarks:
            tasks = load_tasks(benchmark, args.limit, args.fim_langs)
            generations = run_generation(name, model_info, benchmark, tasks, out_dir, args.max_new_tokens)
            if benchmark == "fim":
                scores.update(score_fim(tasks, generations))
            else:
                scores.update(score_execution(name, benchmark, tasks, generations, out_dir, args.workers))
            result = {"model": name, "path": str(paths[name]), "setup": model_info[2],
                      "limit": args.limit, "scores": scores}
            result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"[{name}] {benchmark}: " + ", ".join(f"{k} {v}" for k, v in scores.items()
                                                       if not k.endswith("tasks")), flush=True)
        del model_info
        if device == "cuda":
            torch.cuda.empty_cache()

    print_summary(args.output_dir)


if __name__ == "__main__":
    main()
