[CmdletBinding()]
param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string]$DataRoot = "",
    [string[]]$Datasets = @(
        "house_votes_84",
        "balance_scale",
        "tic_tac_toe",
        "car",
        "mushroom",
        "nursery",
        "credit_approval",
        "german_credit",
        "bank_marketing",
        "adult"
    ),
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal",
    [string]$JavaMaxHeap = "64g",
    [int]$Epochs = 150,
    [int[]]$TopK = @(8, 32),
    [int[]]$Seeds = @(42, 1, 2, 3, 4),
    [switch]$SkipJavaBuild,
    [switch]$SkipJavaGen,
    [switch]$SkipCompleted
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
$OutRoot = Join-Path $DataRoot "fca_experiment_outputs_final"

$DatasetConfigs = @{
    # Pure categorical datasets (6)
    "house_votes_84"  = @{ LabelColumn = "class"; MinSupClassic = 9;   MinSupPos = 9 }
    "balance_scale"   = @{ LabelColumn = "class"; MinSupClassic = 1;   MinSupPos = 6 }
    "tic_tac_toe"     = @{ LabelColumn = "class"; MinSupClassic = 1;   MinSupPos = 9 }
    "car"             = @{ LabelColumn = "class"; MinSupClassic = 1;   MinSupPos = 17 }
    "mushroom"        = @{ LabelColumn = "class"; MinSupClassic = 1;   MinSupPos = 406 }
    "nursery"         = @{ LabelColumn = "class"; MinSupClassic = 1;   MinSupPos = 130 }
    # Mixed-type datasets (4)
    "credit_approval" = @{ LabelColumn = "class"; MinSupClassic = 21;  MinSupPos = 21 }
    "german_credit"   = @{ LabelColumn = "class"; MinSupClassic = 50;  MinSupPos = 50 }
    "bank_marketing"  = @{ LabelColumn = "class"; MinSupClassic = 300; MinSupPos = 300 }
    "adult"           = @{ LabelColumn = "class"; MinSupClassic = 200; MinSupPos = 200 }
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

foreach ($ds in $Datasets) {
    if (-not $DatasetConfigs.ContainsKey($ds)) {
        throw "Unknown dataset '$ds'. Supported: $($DatasetConfigs.Keys -join ', ')"
    }
}

if (-not (Test-Path $GnnDir)) {
    throw "Cannot find FCA_GNN directory: $GnnDir"
}

New-Item -ItemType Directory -Force -Path $GenRoot, $OutRoot | Out-Null

Write-Host "=== Checking Python / Device ($Device) ==="
$DeviceCheck = "import sys, torch; req = '$Device'.strip().lower(); cuda_ok = torch.cuda.is_available(); print('PyTorch:', torch.__version__, 'CUDA available:', cuda_ok); (print('GPU 0:', torch.cuda.get_device_name(0)) if cuda_ok else None); (sys.stderr.write('ERROR: CUDA requested but not available in this Python environment.\n') if (req.startswith('cuda') and not cuda_ok) else None); sys.exit(1 if (req.startswith('cuda') and not cuda_ok) else 0)"
Invoke-PythonCommand -PythonArgs @("-c", $DeviceCheck)

$TrainScript = Join-Path $GnnDir "scripts\run_all_experiments.py"
$SummaryScript = Join-Path $ExpDir "code\summarize_final_results.py"
$ExpectedRunsPerDataset = 3 * $TopK.Count * $Seeds.Count
$JavaBuilt = $false
$TotalSw = [System.Diagnostics.Stopwatch]::StartNew()

foreach ($ds in $Datasets) {
    $cfg = $DatasetConfigs[$ds]
    $DsRawDir = Join-Path $RawRoot $ds
    $DsGenDir = Join-Path $GenRoot "${ds}_input"
    $DsResultsDir = Join-Path (Join-Path $OutRoot "${ds}_output") "results"

    if ($SkipCompleted -and (Test-Path $DsResultsDir)) {
        $ExistingSummaries = Get-ChildItem -Path $DsResultsDir -Filter "suite_summary_*.csv" -ErrorAction SilentlyContinue | Sort-Object Name
        if ($ExistingSummaries.Count -gt 0) {
            $LatestLines = (Get-Content $ExistingSummaries[-1].FullName | Measure-Object -Line).Lines
            if ($LatestLines -ge ($ExpectedRunsPerDataset + 1)) {
                Write-Host "Skipping completed dataset '$ds' (found $($ExistingSummaries[-1].Name) with $($LatestLines - 1) runs)."
                continue
            }
        }
    }

    $DsSw = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Final Suite (dual_cpe4 / dual_no_cpe / pos_only_cpe4) | Dataset: $ds"
    Write-Host "Device: $Device | Epochs: $Epochs | TopK: $($TopK -join ',') | Seeds: $($Seeds -join ',')"
    Write-Host "Output: $OutRoot"
    Write-Host "============================================================"

    $ConceptFeatFile = Join-Path $DsGenDir "${ds}_positive_object_concept_concept_features.csv"
    $NeedsJavaGen = (-not $SkipJavaGen) -and (-not (Test-Path $ConceptFeatFile))
    if ($NeedsJavaGen) {
        if (-not (Test-Path $FcaDir)) {
            throw "Generated input missing at $DsGenDir and FCA repo not found at $FcaDir"
        }
        $DataCsv = Join-Path $DsRawDir "${ds}.csv"
        $ColCsv = Join-Path $DsRawDir "${ds}_col.csv"
        if ((-not (Test-Path $DataCsv)) -or (-not (Test-Path $ColCsv))) {
            throw "Generated input missing at $DsGenDir and raw CSV missing in $DsRawDir"
        }
        if ((-not $SkipJavaBuild) -and (-not $JavaBuilt)) {
            Write-Host "=== Building Java FCA project ==="
            Push-Location $FcaDir
            try {
                & mvn -q -DskipTests package
                if ($LASTEXITCODE -ne 0) {
                    throw "Maven build failed with exit code $LASTEXITCODE"
                }
                $JavaBuilt = $true
            } finally {
                Pop-Location
            }
        }
        Write-Host "=== Generating concept lattices & bipartite inputs for $ds (minSupClassic=$($cfg.MinSupClassic), minSupPos=$($cfg.MinSupPos)) ==="
        Push-Location $FcaDir
        try {
            & java "-Xmx$JavaMaxHeap" -cp "target\classes" fca.experiment.BuildCategoricalExperimentInput `
                --dataset $ds `
                --input-dir $DsRawDir `
                --output-dir $GenRoot `
                --label-column $cfg.LabelColumn `
                --min-sup-classic "$($cfg.MinSupClassic)" `
                --min-sup-pos "$($cfg.MinSupPos)" `
                --min-sup-neg "1" `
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

    if (-not (Test-Path $ConceptFeatFile)) {
        throw "Concept feature file not found: $ConceptFeatFile"
    }

    $PyArgs = @(
        $TrainScript,
        "--suite-mode", "final",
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
        "--topk"
    ) + ($TopK | ForEach-Object { "$_" }) + @("--seeds") + ($Seeds | ForEach-Object { "$_" })

    Push-Location $GnnDir
    try {
        Invoke-PythonCommand -PythonArgs $PyArgs
    } finally {
        Pop-Location
    }

    $DsSw.Stop()
    Write-Host "Finished final suite for $ds in $([math]::Round($DsSw.Elapsed.TotalMinutes, 2)) min."
}

if (Test-Path $SummaryScript) {
    Write-Host ""
    Write-Host "=== Generating cross-dataset summary tables ==="
    Invoke-PythonCommand -PythonArgs @($SummaryScript, "--output-root", $OutRoot)
}

$TotalSw.Stop()
Write-Host ""
Write-Host "All requested final datasets completed in $([math]::Round($TotalSw.Elapsed.TotalMinutes, 2)) min."
Write-Host "Outputs directory: $OutRoot"
