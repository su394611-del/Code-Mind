# CodeMind for VS Code

Offline inline code completion for **Python, Java, JavaScript and TypeScript**. CodeMind fills in
the code between what comes before and after your cursor, like the grey suggestions of a cloud
assistant, but the model runs **on your own machine**: your code, keys and IP never leave it.

The extension uses [CodeMind 1.5B](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32), a
fill-in-the-middle model fine-tuned from Qwen2.5-Coder-1.5B on 2 million examples and then aligned
with DPO on preference pairs verified by real unit tests.

## Requirements

- VS Code 1.90 or later.
- Python 3.10+ with the model libraries:
  ```bash
  pip install torch transformers accelerate
  pip install bitsandbytes        # optional: 4-bit weights on an NVIDIA GPU (about 1.2 GB of GPU memory)
  ```
- Hardware: an NVIDIA GPU with 2 GB or more (4-bit) or 4 GB or more (16-bit), or a CPU with 8 GB+ of RAM (slower).
- The model weights: either let the extension download them once from Hugging Face (7.1 GB), or
  point it at a local copy. A local 16-bit copy (about 3.5 GB) loads fastest and needs no network.

## Install

1. Download **[codemind-0.1.0.vsix](https://github.com/su394611-del/Code-Mind/raw/main/vscode-extension/dist/codemind-0.1.0.vsix)** (25 KB; SHA-256 `73a3aad14fba62d62a9ca60c76c3d1dce6f32a2c5b90dc1d5260036dc1879264`).
   In VS Code, open **Extensions** → **⋯** → **Install from VSIX…** and choose it
   (or run `code --install-extension codemind-0.1.0.vsix`).
2. Open **Settings** → search **CodeMind**:
   - **Model Path**: your local model folder, for example `D:\codemind-bucket\checkpoints\codemind-all-bf16`,
     or leave the default `sudhanshu42844/codemind-1.5b-fp32` to download it.
   - **Python Path**: the Python that has `torch` and `transformers` (for example a conda environment's `python.exe`).
3. Open a Python, Java, JavaScript or TypeScript file. The status bar shows **CodeMind loading**, then **✓ CodeMind**.

## Use

- Type and pause: a grey suggestion appears. **Tab** accepts it, **Esc** dismisses it.
- **Ctrl+Alt+Space** (Cmd+Alt+Space on Mac) asks for a suggestion at the cursor.
- Click **CodeMind** in the status bar to turn suggestions on or off, restart the model, open the log or the settings.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `codemind.enabled` | `true` | Show inline suggestions while typing |
| `codemind.modelPath` | `sudhanshu42844/codemind-1.5b-fp32` | Local folder or Hugging Face id |
| `codemind.pythonPath` | `python` | Python with torch + transformers |
| `codemind.device` | `auto` | `auto`, `cuda` or `cpu` |
| `codemind.quantization` | `4bit` | `4bit` (needs bitsandbytes) or `none`; CUDA only |
| `codemind.multiline` | `false` | Allow suggestions longer than one line |
| `codemind.maxNewTokens` | `64` | Maximum tokens per suggestion |
| `codemind.debounceMs` | `175` | Pause after typing before asking |
| `codemind.prefixTokens` / `suffixTokens` | `1024` / `512` | Context before / after the cursor |
| `codemind.preload` | `true` | Load the model when a supported file opens |
| `codemind.logTimings` | `false` | Log how long each suggestion took |

## Privacy

The model runs in a local Python process started by the extension (`codemind_worker.py`). The
extension makes no network requests. With a local model folder, Hugging Face libraries are also
switched to offline mode; with a Hugging Face id, the weights are downloaded once and cached.

## Troubleshooting

Run **CodeMind: Show Log**. Common messages:

| Message | Fix |
|---|---|
| `Could not start Python` | Set **Python Path** to a Python executable |
| `No module named 'torch'` / `'transformers'` | Install them into that Python |
| `bitsandbytes is not installed` | Optional: `pip install bitsandbytes`, or set **Quantization** to `none` |
| `CUDA out of memory` | Keep **Quantization** at `4bit`, or set **Device** to `cpu` |
| `no fill-in-the-middle tokens` | **Model Path** is not a CodeMind/Qwen2.5-Coder model |

## Links

- Model: [huggingface.co/sudhanshu42844/codemind-1.5b-fp32](https://huggingface.co/sudhanshu42844/codemind-1.5b-fp32)
- Source and documentation: [github.com/su394611-del/Code-Mind](https://github.com/su394611-del/Code-Mind) ([wiki](https://github.com/su394611-del/Code-Mind/wiki))
- Project page: [su394611-del.github.io/codemind](https://su394611-del.github.io/codemind/)

Licence: Apache-2.0. Built on Qwen2.5-Coder-1.5B (Apache-2.0).
