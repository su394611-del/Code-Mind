<#
Download the finished CodeMind training from the TPU to C:\HF_Projects\1\2\7.

  .\tpu\download_results.ps1          # final model + models/ folder + train.log (about 6-7 GB)
  .\tpu\download_results.ps1 -All     # everything in ~/codemind except data/ (can be 25+ GB)

Steps: checks the export exists, packs it into one .tar on the TPU, downloads that
one file, unpacks it into the target folder and lists what arrived. The TPU is not
deleted; do that after checking the files.
#>
param(
    [string]$Name = "codemind-v6e8",
    [string]$Zone = "asia-northeast1-b",
    [string]$Project = "codemind-516306",
    [string]$Target = "C:\HF_Projects\1\2\7",
    [switch]$All
)
$ErrorActionPreference = "Stop"

function Invoke-Remote([string]$Command) {
    gcloud compute tpus tpu-vm ssh $Name "--zone=$Zone" "--project=$Project" --command=$Command
    if ($LASTEXITCODE) { throw "Remote command failed: $Command" }
}

Write-Host "Checking the exported model on $Name..." -ForegroundColor Cyan
Invoke-Remote ("tail -n 3 ~/train.log ; " +
               "test -d ~/codemind/checkpoints/codemind_sft/final || { echo 'final model folder not found' ; exit 1 ; } ; " +
               "du -sh ~/codemind/checkpoints/codemind_sft/final ~/codemind/models")

if ($All) {
    $pack = "tar -cf ~/codemind_results.tar -C ~ --exclude=codemind/data codemind train.log"
} else {
    $pack = "tar -cf ~/codemind_results.tar -C ~/codemind checkpoints/codemind_sft/final models -C ~ train.log"
}
Write-Host "Packing the results into one file on the TPU..." -ForegroundColor Cyan
Invoke-Remote "$pack && ls -lh ~/codemind_results.tar"

New-Item -ItemType Directory -Force -Path $Target | Out-Null
$tarFile = Join-Path $Target "codemind_results.tar"
Write-Host "Downloading to $tarFile (6-7 GB can take 30-90 minutes)..." -ForegroundColor Cyan
gcloud compute tpus tpu-vm scp "${Name}:codemind_results.tar" $tarFile "--zone=$Zone" "--project=$Project"
if ($LASTEXITCODE) { throw "Download failed. Run the script again to retry." }

Write-Host "Unpacking into $Target..." -ForegroundColor Cyan
tar -xf $tarFile -C $Target
if ($LASTEXITCODE) { throw "Unpacking failed; the download is kept at $tarFile." }
Remove-Item $tarFile

$final = Join-Path $Target "checkpoints\codemind_sft\final"
$files = Get-ChildItem $final -Recurse -File
$files | Select-Object @{n = "File"; e = { $_.FullName.Substring($final.Length + 1) } },
                       @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -AutoSize
"{0} files, {1:N2} GB in {2}" -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1GB), $final | Write-Host -ForegroundColor Green
$models = Join-Path $Target "models"
if (Test-Path $models) {
    $m = Get-ChildItem $models -Recurse -File
    "{0} files, {1:N2} GB in {2}" -f $m.Count, (($m | Measure-Object Length -Sum).Sum / 1GB), $models | Write-Host -ForegroundColor Green
}
Write-Host "Training log: $(Join-Path $Target 'train.log')" -ForegroundColor Green
Write-Host "When the files look right, delete the TPU to stop billing:" -ForegroundColor Yellow
Write-Host "  .\tpu\launch_tpu.ps1 -Name $Name -Zone $Zone -Action delete" -ForegroundColor Yellow
