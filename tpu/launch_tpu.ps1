<#
Train CodeMind on a Cloud TPU v5e (4 chips) from Windows PowerShell.
Run from the Qwen2.5-Coder folder.

Full SFT (default: all 1.5B Base weights + MoE, sharded across the 4 chips with FSDP):
  .\tpu\launch_tpu.ps1                                   # create TPU (tries each zone), upload, set up, start
  .\tpu\launch_tpu.ps1 -Action restart -Steps 60000      # upload current code, (re)start training
  .\tpu\launch_tpu.ps1 -Action restart -Steps 60000 -Resume   # continue from the last checkpoint
  .\tpu\launch_tpu.ps1 -Action logs                      # training log (start and latest lines)
  .\tpu\launch_tpu.ps1 -Action fetch                     # download the final model to .\checkpoints\tpu
  .\tpu\launch_tpu.ps1 -Action delete                    # delete the TPU (stops billing)

Older router/adapter-only training: add -Trainer adapters.

Defaults: v5litepod-4 on demand, data\fim-stack\train (+ its validation split) at
512 tokens, 4 examples per chip per step (16 per step). Add -Spot for the cheaper
interruptible option (a preemption deletes the VM and any checkpoint on it).
#>
param(
    [ValidateSet("start", "restart", "logs", "fetch", "delete")] [string]$Action = "start",
    [ValidateSet("sft", "adapters")] [string]$Trainer = "sft",
    [string]$Project = $env:GOOGLE_CLOUD_PROJECT,
    [string]$Zone = "",
    [string[]]$Zones = @("us-south1-a", "us-central1-a", "us-west4-a", "us-east5-b", "us-east1-c",
                         "us-west1-c", "europe-west4-b", "asia-southeast1-b", "asia-east1-c"),
    [string]$Name = "codemind-tpu4",
    [string]$Type = "v5litepod-4",
    [string]$Version = "v2-alpha-tpuv5-lite",
    [string]$Data = "data/fim-stack/train",
    [int]$Steps = 20000,
    [int]$BatchSize = 4,
    [int]$GradAccum = 1,
    [int]$MaxLength = 512,
    [int]$AttentionWindow = 0,
    [double]$LearningRate = 2e-5,
    [int]$EvalEvery = 2000,
    [int]$CheckpointEvery = 2000,
    [switch]$GradientCheckpointing,
    [string]$OutputDir = "checkpoints/codemind_sft",
    [string]$Output = "checkpoints/qwen_moe_tpu.safetensors",
    [switch]$Spot,
    [switch]$Resume
)
$ErrorActionPreference = "Stop"
if (-not $Project) { throw "Set your Google Cloud project: pass -Project <id> or set `$env:GOOGLE_CLOUD_PROJECT." }
$root = Split-Path -Parent $PSScriptRoot
$zoneFile = Join-Path $PSScriptRoot "$Name.zone"
if (-not $Zone -and (Test-Path $zoneFile)) { $Zone = (Get-Content $zoneFile -Raw).Trim() }
$Data = $Data -replace "\\", "/"
$EvalData = $Data -replace "/train/?$", "/validation"
$hasEval = ($EvalData -ne $Data) -and (Test-Path (Join-Path $root $EvalData))

function Invoke-Remote([string]$Command) {
    gcloud compute tpus tpu-vm ssh $Name "--zone=$Zone" "--project=$Project" --command=$Command
    if ($LASTEXITCODE) { throw "Remote command failed: $Command" }
}

function Test-Tpu([string]$InZone) {
    $ErrorActionPreference = "Continue"  # Windows PowerShell 5.1 turns redirected stderr into errors.
    $state = gcloud compute tpus tpu-vm describe $Name "--zone=$InZone" "--project=$Project" --format="value(state)" 2>$null
    return ($LASTEXITCODE -eq 0 -and $state)
}

function Send-Code {
    # Code plus the small validation split; the large training data is uploaded only by "start".
    $code = Join-Path $env:TEMP "codemind-code.tgz"
    $items = @("offline", "tpu")
    if ($hasEval) { $items += $EvalData }
    tar -czf $code --exclude="__pycache__" -C $root @items
    if ($LASTEXITCODE) { throw "Packing code failed." }
    gcloud compute tpus tpu-vm scp $code "${Name}:codemind-code.tgz" "--zone=$Zone" "--project=$Project"
    if ($LASTEXITCODE) { throw "Code upload failed." }
    Invoke-Remote "mkdir -p ~/codemind && tar -xzf ~/codemind-code.tgz -C ~/codemind && sed -i 's/\r$//' ~/codemind/tpu/setup_tpu.sh"
}

function Start-Training {
    # Stop any trainer already on the TPU, including its per-chip worker processes
    # (multiprocessing spawn children), and clear libtpu's lock so the chips are free.
    # The [t]/[s]/[m] brackets keep pkill from matching this ssh command's own shell.
    Invoke-Remote ("pkill -9 -f '[t]rain_moe_router_xla|[s]ft_tpu' ; pkill -9 -f '[m]ultiprocessing.spawn' ; " +
                   "sleep 5 ; sudo rm -f /tmp/libtpu_lockfile ; " +
                   "echo Python processes left: `$(pgrep -c python3 || true) ; true")
    $extra = if ($AttentionWindow -gt 0) { " --attention-window $AttentionWindow" } else { "" }
    if ($Trainer -eq "sft") {
        if ($hasEval) { $extra += " --eval-data $EvalData" }
        if ($GradientCheckpointing) { $extra += " --gradient-checkpointing" }
        if ($Resume) { $extra += " --resume" }
        $lr = $LearningRate.ToString([Globalization.CultureInfo]::InvariantCulture)
        $script = "offline/sft_tpu.py --data $Data --output-dir $OutputDir --steps $Steps " +
                  "--batch-size $BatchSize --grad-accum $GradAccum --max-length $MaxLength --lr $lr " +
                  "--eval-every $EvalEvery --checkpoint-every $CheckpointEvery --log-every 20$extra"
        $target = $OutputDir
    } else {
        if ($Resume) { $extra += " --resume " + [IO.Path]::ChangeExtension($Output, ".resume.pt") }
        $script = "offline/train_moe_router_xla.py --data $Data --output $Output --steps $Steps " +
                  "--batch-size $BatchSize --max-length $MaxLength --checkpoint-every 500 --log-every 20$extra"
        $target = $Output
    }
    Invoke-Remote ("cd ~/codemind && PATH=`$HOME/.local/bin:`$PATH setsid nohup python3 $script " +
                   "> ~/train.log 2>&1 < /dev/null &")
    $perStep = 4 * $BatchSize * $GradAccum
    Write-Host "Training started ($Trainer): $Steps steps x $perStep examples, $MaxLength tokens -> $target" -ForegroundColor Green
    Write-Host "Progress: .\tpu\launch_tpu.ps1 -Action logs   |   Stop billing: .\tpu\launch_tpu.ps1 -Action delete" -ForegroundColor Yellow
}

if ($Action -ne "start" -and -not $Zone) { throw "No zone recorded for '$Name'. Pass -Zone." }

switch ($Action) {
    "start" {
        if ($Zone -and (Test-Tpu $Zone)) {
            Write-Host "Reusing existing TPU '$Name' in $Zone." -ForegroundColor Cyan
            Set-Content -Path $zoneFile -Value $Zone  # later -Action logs/restart/delete find it without -Zone
        } else {
            $candidates = if ($Zone) { @($Zone) } else { $Zones }
            $Zone = ""
            foreach ($candidate in $candidates) {
                Write-Host "Creating $Type '$Name' in $candidate..." -ForegroundColor Cyan
                $create = @("compute", "tpus", "tpu-vm", "create", $Name, "--zone=$candidate", "--project=$Project",
                            "--accelerator-type=$Type", "--version=$Version")
                if ($Spot) { $create += "--spot" }
                gcloud @create
                if ($LASTEXITCODE -eq 0) { $Zone = $candidate; break }
                if (Test-Tpu $candidate) {  # A failed create can leave a broken node behind.
                    gcloud compute tpus tpu-vm delete $Name "--zone=$candidate" "--project=$Project" --quiet
                }
            }
            if (-not $Zone) { throw "No zone had $Type capacity. Retry later, add -Spot, or use -Type v5litepod-1." }
            Set-Content -Path $zoneFile -Value $Zone
            Write-Host "Created '$Name' in $Zone." -ForegroundColor Green
        }

        Write-Host "Packing $Data..." -ForegroundColor Cyan
        $dataArchive = Join-Path $env:TEMP "codemind-data.tgz"
        tar -czf $dataArchive -C $root $Data
        if ($LASTEXITCODE) { throw "Packing data failed. Check -Data." }
        "{0:N2} GB of data to upload" -f ((Get-Item $dataArchive).Length / 1GB) | Write-Host
        Write-Host "Uploading..." -ForegroundColor Cyan
        Send-Code
        gcloud compute tpus tpu-vm scp $dataArchive "${Name}:codemind-data.tgz" "--zone=$Zone" "--project=$Project"
        if ($LASTEXITCODE) { throw "Data upload failed." }

        Write-Host "Installing PyTorch/XLA and downloading the Base model on the TPU..." -ForegroundColor Cyan
        Invoke-Remote "tar -xzf ~/codemind-data.tgz -C ~/codemind && bash ~/codemind/tpu/setup_tpu.sh"
        Start-Training
    }
    "restart" {
        Send-Code
        Start-Training
    }
    "logs" { Invoke-Remote "head -n 12 ~/train.log ; echo ----- latest ----- ; tail -n 30 ~/train.log" }
    "fetch" {
        $target = Join-Path $root "checkpoints\tpu"
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        # Full SFT: only the exported model (about 3 GB), not the per-chip training checkpoints.
        $remote = if ($Trainer -eq "sft") { "codemind/$OutputDir/final" } else { "codemind/checkpoints" }
        gcloud compute tpus tpu-vm scp --recurse "${Name}:$remote" $target "--zone=$Zone" "--project=$Project"
        if ($LASTEXITCODE) { throw "Download failed (has training finished? check -Action logs)." }
        Write-Host "Copied $remote to $target" -ForegroundColor Green
    }
    "delete" {
        # A TPU created through a queued request (console "Enable queueing") is removed with its request.
        $ErrorActionPreference = "Continue"
        $queued = gcloud compute tpus queued-resources describe $Name "--zone=$Zone" "--project=$Project" --format="value(name)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $queued) {
            gcloud compute tpus queued-resources delete $Name "--zone=$Zone" "--project=$Project" --force --quiet
        } else {
            gcloud compute tpus tpu-vm delete $Name "--zone=$Zone" "--project=$Project" --quiet
        }
        if ($LASTEXITCODE) { throw "Delete failed." }
        Remove-Item $zoneFile -ErrorAction SilentlyContinue
        Write-Host "Deleted $Name. Billing for it has stopped." -ForegroundColor Green
    }
}
