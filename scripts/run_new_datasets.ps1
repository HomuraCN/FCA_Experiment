param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string[]]$Datasets = @("german_credit", "adult", "bank_marketing", "cmc", "credit_approval", "heart_cleveland"),
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal",
    [string]$JavaMaxHeap = "64g",
    [switch]$SkipPython
)

& "$PSScriptRoot\run_windows_pipeline.ps1" `
    -WorkRoot $WorkRoot `
    -Datasets $Datasets `
    -Device $Device `
    -CondaEnv $CondaEnv `
    -JavaMaxHeap $JavaMaxHeap `
    -SkipPython:$SkipPython
