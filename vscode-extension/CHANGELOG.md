# Changelog

## 0.1.0 (2 December 2026)

- First CodeMind release, based on the earlier "Qwen Local FIM" prototype in `offline/vscode-fim`.
- Uses the CodeMind DPO model (`sudhanshu42844/codemind-1.5b-fp32`) by default, or any local folder.
- Settings for model path, device (auto/CUDA/CPU), 4-bit loading, multi-line suggestions, token budgets and debounce.
- Commands: Suggest at Cursor (Ctrl+Alt+Space), turn on/off, restart the model, show log, options menu.
- Loads the model when a supported file opens and offers a suggestion as soon as it is ready.
