param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal",
    [string]$JavaMaxHeap = "64g"
)

& "$PSScriptRoot\run_windows_pipeline.ps1" `
    -WorkRoot $WorkRoot `
    -Datasets @("german_credit", "adult", "chess_kr_vs_kp") `
    -Device $Device `
    -CondaEnv $CondaEnv `
    -JavaMaxHeap $JavaMaxHeap
