# Runs the CodeMind benchmark: a 10-task quick check, then (if it passes) the full run.
# Output is shown here and saved to eval_logs\quick.log and eval_logs\full.log.
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
New-Item -ItemType Directory -Force -Path "eval_logs" | Out-Null

Write-Host "CodeMind benchmark - quick check (10 tasks per benchmark, both models)" -ForegroundColor Cyan
python -u offline/eval_codegen.py --limit 10 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "eval_logs\quick.log"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Quick check failed (exit code $LASTEXITCODE). See eval_logs\quick.log." -ForegroundColor Red
    "QUICK_CHECK_FAILED $LASTEXITCODE" | Add-Content "eval_logs\quick.log"
    return
}
"QUICK_CHECK_DONE" | Add-Content "eval_logs\quick.log"

Write-Host ""
Write-Host "Quick check passed. Starting the full benchmark (several hours; you can leave this window open)." -ForegroundColor Green
python -u offline/eval_codegen.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "eval_logs\full.log"
if ($LASTEXITCODE -ne 0) {
    "FULL_RUN_FAILED $LASTEXITCODE" | Add-Content "eval_logs\full.log"
    Write-Host "Full run stopped (exit code $LASTEXITCODE). Run this file again to continue where it stopped." -ForegroundColor Red
} else {
    "FULL_RUN_DONE" | Add-Content "eval_logs\full.log"
    Write-Host "Full benchmark finished. Results: eval_results\ (summary: python offline/eval_codegen.py --summary)" -ForegroundColor Green
}
