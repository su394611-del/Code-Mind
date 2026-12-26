# CodeMind

CodeMind is an offline code-completion model: it fills in the code between what comes before
and after the cursor (fill-in-the-middle, FIM) in **Python, Java, JavaScript and TypeScript**,
and is small enough (1.54B parameters) to run on a laptop, so your code never leaves your machine.

It extends [Qwen2.5-Coder-1.5B Base](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) with hybrid
sliding-window attention and a sparse mixture of low-rank adapter experts, and is trained in two stages:

1. **Supervised fine-tuning (SFT)** on 2,000,000 FIM examples from The Stack Dedup (this repository).
2. **RLHF with DPO** on 402 preference pairs where the chosen completion passed its unit tests
   and the rejected one failed them.

> **CodeMind V2** has its own repository, [Code-Mind-V2](https://github.com/su394611-del/Code-Mind-V2). It is source-available,
> for non-commercial use only. CodeMind V2.1 will be fully open source. This repository (V1) stays Apache-2.0.

| | |
|---|---|
| Model weights and card | [sudhanshu42844/codemind-1.5b-fp32](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32) |
| Overview Space | [huggingface.co/spaces/sudhanshu42844/codemind](https://huggingface.co/spaces/sudhanshu42844/codemind) |
| Project page | [su394611-del.github.io/codemind](https://su394611-del.github.io/codemind/) |
| Design documents | [High-level design](https://su394611-del.github.io/codemind/design/hld/) · [Low-level design](https://su394611-del.github.io/codemind/design/lld/) |
| Benchmark results page | [su394611-del.github.io/Code-Mind](https://su394611-del.github.io/Code-Mind/) (`index.html` in this repository) |

```
2M FIM examples ──► SFT (8 TPU chips, FSDP) ──► SFT model ──► sample 8 fills per problem
                                                                   │
                     CodeMind + DPO ◄── DPO (1 chip) ◄── pass/fail pairs ◄── run the unit tests
```

## Repository layout

| Path | Contents |
|---|---|
| `offline/` | **CodeMind code:** FIM data preparation, TPU SFT, sparse MoE, local runners, evaluation, VS Code extension prototype |
| `tpu/` | **CodeMind code:** PowerShell/Bash scripts to create, set up, run, download from and delete the Cloud TPU VM |
| `run_codemind_benchmark.ps1`, `.cmd` | Run the CodeMind-vs-Qwen benchmark: a 10-task quick check, then the full run |
| `vscode-extension/` | **CodeMind for VS Code:** offline inline completions using the DPO model ([install](vscode-extension/README.md)) |
| `index.html` | The benchmark results page served by GitHub Pages |
| `finetuning/`, `examples/`, `demo/`, `qwencoder-eval/`, `source/` | Reference code from the [Qwen2.5-Coder repository](https://github.com/QwenLM/Qwen2.5-Coder) (Apache-2.0). `offline/eval_codegen.py` uses the benchmark data in `qwencoder-eval/base`. |

Datasets and model weights are not stored here: the weights are on Hugging Face, and the
data scripts download or build the datasets.

## Supervised fine-tuning (SFT)

The SFT code is in this repository, under `offline/` and `tpu/`.

| File | Purpose |
|---|---|
| `offline/prepare_fim_corpus.py` | Builds balanced, resumable FIM shards from The Stack Dedup |
| `offline/sft_tpu.py` | Full-parameter FIM SFT with PyTorch/XLA FSDP across all TPU chips |
| `offline/qwen_sparse_mlp.py` | Sparse MoE: token-routed low-rank adapters on the decoder MLPs |
| `offline/run_moe_fim.py` | Local FIM runner; loads `base/` plus `moe.safetensors`; hybrid attention config |
| `offline/export_tpu_checkpoint.py` | Merges per-chip FSDP checkpoint shards into a plain model (`base/`, `moe.safetensors`, `progress.json`) |
| `offline/fim_training_state.py` | Resumable shard reader and run identity for checkpoints |
| `offline/vscode-fim/` | VS Code inline-completion extension prototype ("Qwen Local FIM") with a local Python worker |
| `tpu/launch_tpu.ps1`, `tpu/setup_tpu.sh` | Create the TPU VM, upload code and data, install, start, fetch, delete |
| `tpu/download_results.ps1` | Pack the finished run on the TPU and download it in one file |

### Data

- Source: [`bigcode/the-stack-dedup`](https://huggingface.co/datasets/bigcode/the-stack-dedup), files
  in the four languages (`.py`, `.java`, `.js`/`.mjs`/`.cjs`, `.ts`/`.tsx`).
- Licence filter: only MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause and ISC repositories.
- Secret filter: files with private keys or GitHub/AWS-style tokens are skipped.
- FIM windows: the middle is 1–4 real code lines (not comments or blank lines),
  with non-empty prefix and suffix context around it.
- Split: by repository (about 2% validation), so validation code never shares a repository with training code.
- Format: JSON Lines shards with `prefix`, `middle`, `suffix` (40 training shards).

### Model

- Base: Qwen2.5-Coder-1.5B Base, **all weights trained**.
- Hybrid attention (`--attention-window 96`): a 96-token sliding window in three of
  every four layers; every fourth layer, including the last, attends to the full prefix.
  Stored in the Qwen2 config as `layer_types` + `sliding_window`.
- Sparse MoE (`qwen_sparse_mlp.py`): in the final two decoder layers, a router sends each
  token to the top 2 of 4 rank-8 low-rank adapters that correct the MLP output; a load-balancing
  loss (weight 0.01) keeps the experts in use.

### Training (`sft_tpu.py`)

- PyTorch/XLA FSDP: each `Qwen2DecoderLayer` is its own FSDP unit; float32 master weights,
  gradients and AdamW state are sharded across the chips; forward/backward run in bfloat16.
- Prompt: `<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|endoftext|>`;
  the loss covers the middle and EOS only.
- Every batch is right-padded to `--max-length` (512) so XLA compiles the step once.
- Optimiser defaults: AdamW (β 0.9/0.95), learning rate 2e-5 for the Base weights and 1e-4
  for routers/adapters, weight decay 0.1, 500 warm-up steps then cosine decay to 10%, gradient
  clipping at 1.0.
- Each chip writes its own checkpoint shard every 2,000 steps; `--resume` continues on the
  same chip count, and `export_tpu_checkpoint.py` + `--continue-data` moves a run to a different one.

The published run used 8 chips × 8 examples (64 per step) at 512 tokens with adapter rank 8
and window 96, for 31,250 steps (2,000,000 examples, about 4.6 hours). Held-out FIM loss went
from 2.571 to 2.370 (perplexity 10.7).

```bash
# on the TPU VM, from the repository root (launch_tpu.ps1 does this for you)
python3 offline/sft_tpu.py --data data/fim-stack/train --eval-data data/fim-stack/validation \
    --output-dir checkpoints/codemind_sft --steps 31250 --batch-size 8 --max-length 512 \
    --attention-window 96
```

Output: `checkpoints/codemind_sft/final/base/` (bf16 Qwen2 checkpoint + tokenizer) and
`final/moe.safetensors` (routers and adapters). The `base/` folder is the input to the RLHF stage.


## VS Code extension

`vscode-extension/` contains **CodeMind for VS Code**: grey inline suggestions while you type in
Python, Java, JavaScript and TypeScript, from the DPO model running in a local Python process.
**[Download codemind-0.1.0.vsix](https://github.com/su394611-del/Code-Mind/raw/main/vscode-extension/dist/codemind-0.1.0.vsix)** and install it with **Extensions → ⋯ → Install from VSIX…**, then set **CodeMind: Model Path** to a
local model folder or leave the Hugging Face default. See [vscode-extension/README.md](vscode-extension/README.md).
It replaces the earlier `offline/vscode-fim` prototype.

## Evaluation

`offline/eval_codegen.py` benchmarks CodeMind against the original Qwen2.5-Coder-1.5B on the same
machine with the same settings (greedy decoding, one sample per task, Qwen's EvalPlus prompts and stop words):

| Benchmark | Tasks | Scoring |
|---|---|---|
| HumanEval / HumanEval+ | 164 | outputs compared with the reference solution's on the original and the extra EvalPlus inputs |
| MBPP / MBPP+ | 399 | the same, for MBPP+ |
| HumanEval single-line FIM (Python, Java, JavaScript) | 4,792 holes | exact match of the missing line, and edit similarity |

```powershell
python offline/eval_codegen.py --limit 10      # quick check, both models, every benchmark
python offline/eval_codegen.py                 # full run (several hours; resumes if interrupted)
python offline/eval_codegen.py --summary       # print the results table
.\run_codemind_benchmark.ps1                   # quick check, then the full run, with logs in eval_logs\
```

Generated code runs in separate Python processes with a time limit, as in all HumanEval-style benchmarks.

## RLHF with DPO

The RLHF pipeline (`codemind_rlhf`, run on the same Cloud TPU v6e-8) is kept in a separate
project and is not yet in this repository. In short:

- **Problems with unit tests:** HumanEval+ (164) for Python; MultiPL-E HumanEval + MBPP for Java,
  JavaScript and TypeScript (500 each).
- **Sampling:** 8 completions per problem on 8 TPU chips, one process per chip, with a fixed-shape
  decoder so XLA compiles once per prompt bucket instead of once per token.
- **Execution reward:** every completion is run against its tests with `python`, `node`,
  `tsc` + `node` or `javac` + `java`; a problem gives one pair when at least one completion passes
  and another fails. No learned reward model or human labels are used (reinforcement learning
  from execution feedback).

### DPO training

| Setting | Value |
|---|---|
| Trainer | TRL `DPOTrainer` (sigmoid loss), PyTorch/XLA, **one** TPU chip |
| Policy | all weights in float32 (`dpo.policy_fp32`) |
| Reference | the SFT model, frozen, bfloat16 |
| β · learning rate · optimiser | 0.1 · 5e-6 · Adafactor |
| Batch | 1 pair per micro-batch × 16 accumulation steps |
| Length | `dpo.max_length` 768; every batch padded to exactly 768 on TPU |
| Split | 381 training pairs, 21 held out (5%), 1 epoch |
| Output | one model for all four languages (`checkpoints/codemind-all`), float32 |

TPU-specific behaviour in the DPO trainer, each the fix for a real failure:

- **Run pinned to one chip** (`TPU_VISIBLE_CHIPS=0`). With all 8 chips visible,
  Accelerate's start-up synchronisation waits for 8 processes and hangs.
- **`bf16=False` on TPU.** The bf16 flag makes Accelerate set `XLA_USE_BF16`, which silently
  casts the float32 policy to bfloat16 and loses DPO-sized updates.
- **No gradient checkpointing on TPU.** `torch.utils.checkpoint` calls `getattr(torch, "xla")` and crashes.
- **Single-chip gather/reduce are identities.** Accelerate's XLA collectives fail with one process.
- **`xm.mark_step()` after every micro-batch.** Transformers prefetches all accumulation
  micro-batches; without a step marker XLA traces them as one graph (16× memory, long compiles).


### Results (2 December 2026)

| Language | Problems | Pairs |
|---|---|---|
| Python | 164 | 34 |
| JavaScript | 500 | 154 |
| TypeScript | 500 | 146 |
| Java | 500 | 68 |
| **Total** | | **402** |

The whole run took 51 minutes: about 20 minutes of pair generation and scoring on 8 chips,
then 27 minutes of DPO on one chip (381 training pairs, 1 epoch), including compilation. On the 21 held-out pairs: DPO loss 0.693 → 0.456,
preference accuracy **81%** (17 of 21), reward margin 0.82.

Preference accuracy measures ranking, not generation; a before-and-after pass@1 comparison of
the SFT and DPO models is still to do (`python -m codemind_rlhf eval`).


## Known limitations

- **MoE adapters are not part of DPO.** The DPO stage loads `final/base` only, so the published
  DPO checkpoint is the dense model without the SFT routers and adapters.
- **Small held-out set.** The 81% preference accuracy comes from 21 pairs; it measures ranking,
  not pass@1.
- **Java yields the fewest pairs** (68 of 500 problems); compile errors are the first suspect.
- **Short training context.** SFT used 512-token examples; much longer files are untested.

## Technical report

Shukla, S. (2026). *CodeMind V1: Technical and Reproducibility Report*. Zenodo. [zenodo.org/records/25662953](https://zenodo.org/records/25662953) · DOI [10.5281/zenodo.25662953](https://doi.org/10.5281/zenodo.25662953) · [PDF](https://su394611-del.github.io/Code-Mind/reports/codemind-v1-technical-report.pdf) · ORCID [0009-0008-1660-1544](https://orcid.org/0009-0008-1660-1544)

On the benchmark in the report, V1 scores below its base model: 10.4% exact match on 1,000 held-out gaps, against 28.1% for Qwen2.5-Coder-1.5B.

## Licence and sources

Apache-2.0 (see `LICENSE`). The reference folders from Qwen2.5-Coder keep their original Apache-2.0
licence and notices.

- Base model: [Qwen/Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) (Apache-2.0).
- SFT data: [The Stack Dedup](https://huggingface.co/datasets/bigcode/the-stack-dedup), permissive-licence files only.
- DPO problems: [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E) (MIT) and
  [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) (EvalPlus).
- Methods: Bavarian et al. (2022), *Efficient Training of Language Models to Fill in the Middle*;
  Rafailov et al. (2023), *Direct Preference Optimization*.
