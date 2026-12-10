[CmdletBinding()]
param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string]$DataRoot = "",
    [string[]]$Datasets = @("balance_scale", "house_votes_84"),
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal",
    [string]$JavaMaxHeap = "64g",
    [int]$MinSupClassic = 0,
    [int]$MinSupPos = 0,
    [int]$MinSupNeg = 1,
    [int]$Epochs = 150,
    [int[]]$TopK = @(8, 32),
    [int[]]$Seeds = @(42, 1, 2, 3, 4),
    [switch]$SkipJavaBuild,
    [switch]$SkipJavaGen,
    [switch]$SkipPython
)

$ErrorActionPreference = "Stop"

$FcaDir = Join-Path $WorkRoot "FCA"
$GnnDir = Join-Path $WorkRoot "FCA_GNN"
$ExpDir = Split-Path $PSScriptRoot -Parent

if ([string]::IsNullOrWhiteSpace($DataRoot)) {
    $LocalExpData = Join-Path $ExpDir "data"
    if (Test-Path (Join-Path $LocalExpData "fca_categorical_inputs")) {
        $DataRoot = $LocalExpData
    } else {
        $DataRoot = $WorkRoot
    }
}

$RawRoot = Join-Path $DataRoot "fca_categorical_inputs"
$GenRoot = Join-Path $DataRoot "fca_generated_inputs"
$OutRoot = Join-Path $DataRoot "fca_experiment_outputs"

$DatasetConfigs = @{
    # Thesis baseline datasets (positive lattice unpruned: MinSupClassic = 1)
    "car"            = @{ LabelColumn = "class";          MinSupClassic = 1;   MinSupPos = 17 }
    "tic_tac_toe"    = @{ LabelColumn = "class";          MinSupClassic = 1;   MinSupPos = 9 }
    "solar_flare_m"  = @{ LabelColumn = "m_class_flares"; MinSupClassic = 1;   MinSupPos = 14 }
    "nursery"        = @{ LabelColumn = "class";          MinSupClassic = 1;   MinSupPos = 130 }
    "mushroom"       = @{ LabelColumn = "class";          MinSupClassic = 1;   MinSupPos = 406 }
    # New mixed-type benchmark datasets (both positive and negative lattices use iceberg thresholds; tunable via -MinSupClassic/-MinSupPos)
    "german_credit"   = @{ LabelColumn = "class";          MinSupClassic = 50;  MinSupPos = 50 }
    "adult"           = @{ LabelColumn = "class";          MinSupClassic = 200; MinSupPos = 200 }
    "bank_marketing"  = @{ LabelColumn = "class";          MinSupClassic = 300; MinSupPos = 300 }
    "cmc"             = @{ LabelColumn = "class";          MinSupClassic = 15;  MinSupPos = 15 }
    "credit_approval" = @{ LabelColumn = "class";          MinSupClassic = 21;  MinSupPos = 21 }
    "heart_cleveland" = @{ LabelColumn = "class";          MinSupClassic = 9;   MinSupPos = 9 }
    # New pure-categorical non-saturated benchmark datasets
    "balance_scale"   = @{ LabelColumn = "class";          MinSupClassic = 1;   MinSupPos = 6 }
    "house_votes_84"  = @{ LabelColumn = "class";          MinSupClassic = 9;   MinSupPos = 9 }
    "chess_kr_vs_kp"  = @{ LabelColumn = "class";          MinSupClassic = 800; MinSupPos = 320 }
}

function Invoke-PythonCommand {
    param([string[]]$PythonArgs)
    if ([string]::IsNullOrWhiteSpace($CondaEnv)) {
        & python -u @PythonArgs
    } else {
        & conda run --no-capture-output -n $CondaEnv python -u @PythonArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Ensure-MushroomInput {
    $MushroomDir = Join-Path $RawRoot "mushroom"
    $MushroomCsv = Join-Path $MushroomDir "mushroom.csv"
    $MushroomCol = Join-Path $MushroomDir "mushroom_col.csv"
    if ((Test-Path $MushroomCsv) -and (Test-Path $MushroomCol)) {
        return
    }
    $RawMushroom = Join-Path $FcaDir "src\main\java\data\uci\mushroom.data"
    if (-not (Test-Path $RawMushroom)) {
        throw "Cannot find raw mushroom.data at: $RawMushroom"
    }
    Write-Host "Preparing mushroom.csv and mushroom_col.csv from $RawMushroom ..."
    $PrepCode = "import csv, pathlib; src = pathlib.Path(r'$RawMushroom'); dst = pathlib.Path(r'$MushroomDir'); dst.mkdir(parents=True, exist_ok=True); rows = [r for r in csv.reader(src.open(encoding='utf-8')) if r]; f = (dst / 'mushroom.csv').open('w', newline='', encoding='utf-8'); w = csv.writer(f, lineterminator='\n'); [w.writerow(r[1:] + [r[0]]) for r in rows]; f.close(); (dst / 'mushroom_col.csv').write_text(','.join([f'f{i}' for i in range(1, 23)] + ['class']) + '\n', encoding='utf-8'); print(f'Prepared mushroom input: {len(rows)} rows -> {dst}')"
    Invoke-PythonCommand -PythonArgs @("-c", $PrepCode)
}

foreach ($ds in $Datasets) {
    if (-not $DatasetConfigs.ContainsKey($ds)) {
        throw "Unknown dataset '$ds'. Supported: $($DatasetConfigs.Keys -join ', ')"
    }
}

if (-not $SkipPython) {
    if (-not (Test-Path $GnnDir)) {
        throw "Cannot find FCA_GNN directory: $GnnDir"
    }
    Write-Host "=== Checking Python / Device ($Device) ==="
    $DeviceCheck = "import sys, torch; req = '$Device'.strip().lower(); cuda_ok = torch.cuda.is_available(); print('PyTorch:', torch.__version__, 'CUDA available:', cuda_ok); (print('GPU 0:', torch.cuda.get_device_name(0)) if cuda_ok else None); (sys.stderr.write('ERROR: CUDA requested but not available in this Python environment.\n') if (req.startswith('cuda') and not cuda_ok) else None); sys.exit(1 if (req.startswith('cuda') and not cuda_ok) else 0)"
    Invoke-PythonCommand -PythonArgs @("-c", $DeviceCheck)
}

if ((-not $SkipJavaGen) -and (-not (Test-Path $FcaDir))) {
    throw "Cannot find FCA directory: $FcaDir"
}

New-Item -ItemType Directory -Force -Path $GenRoot, $OutRoot | Out-Null

if ($Datasets -contains "mushroom") {
    Ensure-MushroomInput
}

if ((-not $SkipJavaGen) -and (-not $SkipJavaBuild)) {
    Write-Host "=== Building Java FCA project ==="
    Push-Location $FcaDir
    try {
        & mvn -q -DskipTests package
        if ($LASTEXITCODE -ne 0) {
            throw "Maven build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

$TrainScript = Join-Path $GnnDir "scripts\run_all_experiments.py"
$TotalSw = [System.Diagnostics.Stopwatch]::StartNew()

foreach ($ds in $Datasets) {
    $cfg = $DatasetConfigs[$ds]
    $EffMinSupClassic = if ($MinSupClassic -gt 0) { $MinSupClassic } else { $cfg.MinSupClassic }
    $EffMinSupPos = if ($MinSupPos -gt 0) { $MinSupPos } else { $cfg.MinSupPos }
    $DsRawDir = Join-Path $RawRoot $ds
    $DsGenDir = Join-Path $GenRoot "${ds}_input"
    $DsSw = [System.Diagnostics.Stopwatch]::StartNew()

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Dataset: $ds | minSupClassic=$EffMinSupClassic | minSupPos=$EffMinSupPos | minSupNeg=$MinSupNeg | label=$($cfg.LabelColumn) | device=$Device"
    Write-Host "DataRoot: $DataRoot"
    Write-Host "============================================================"

    if (-not $SkipJavaGen) {
        $DataCsv = Join-Path $DsRawDir "${ds}.csv"
        $ColCsv = Join-Path $DsRawDir "${ds}_col.csv"
        if ((-not (Test-Path $DataCsv)) -or (-not (Test-Path $ColCsv))) {
            throw "Missing raw CSV files for '$ds' in $DsRawDir"
        }
        Push-Location $FcaDir
        try {
            & java "-Xmx$JavaMaxHeap" -cp "target\classes" fca.experiment.BuildCategoricalExperimentInput `
                --dataset $ds `
                --input-dir $DsRawDir `
                --output-dir $GenRoot `
                --label-column $cfg.LabelColumn `
                --min-sup-classic "$EffMinSupClassic" `
                --min-sup-pos "$EffMinSupPos" `
                --min-sup-neg "$MinSupNeg" `
                --grading "intent" `
                --profile-bins "8" `
                --skip-adjacency "true"
            if ($LASTEXITCODE -ne 0) {
                throw "Java input generation failed for $ds with exit code $LASTEXITCODE"
            }
        } finally {
            Pop-Location
        }
    }

    if (-not $SkipPython) {
        if (-not (Test-Path $DsGenDir)) {
            throw "Generated input directory not found: $DsGenDir"
        }

        $PyArgs = @(
            $TrainScript,
            "--dataset", $ds,
            "--input-dir", $DsGenDir,
            "--output-dir", $OutRoot,
            "--device", $Device,
            "--epochs", "$Epochs",
            "--bipartite-hidden-channels", "32",
            "--heads", "4",
            "--learning-rate", "0.005",
            "--weight-decay", "5e-4",
            "--dropout", "0.5",
            "--cpe-profile-bins", "8",
            "--edge-tiebreak", "intent",
            "--class-weights", "none",
            "--skip-adjacency", "true",
            "--topk"
        ) + ($TopK | ForEach-Object { "$_" }) + @("--seeds") + ($Seeds | ForEach-Object { "$_" })

        Push-Location $GnnDir
        try {
            Invoke-PythonCommand -PythonArgs $PyArgs
        } finally {
            Pop-Location
        }
    }

    $DsSw.Stop()
    Write-Host "Finished $ds in $([math]::Round($DsSw.Elapsed.TotalMinutes, 2)) min."
}

$TotalSw.Stop()
Write-Host ""
Write-Host "All requested datasets completed in $([math]::Round($TotalSw.Elapsed.TotalMinutes, 2)) min."
Write-Host "Outputs directory: $OutRoot"
