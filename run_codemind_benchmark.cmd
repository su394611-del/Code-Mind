@echo off
rem Double-click to run the CodeMind benchmark (quick check, then full run).
powershell -NoExit -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_codemind_benchmark.ps1"
