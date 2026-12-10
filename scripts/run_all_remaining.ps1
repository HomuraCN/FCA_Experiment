param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal"
)

& "$PSScriptRoot\run_windows_pipeline.ps1" `
    -WorkRoot $WorkRoot `
    -Datasets @("tic_tac_toe", "solar_flare_m", "nursery", "mushroom") `
    -Device $Device `
    -CondaEnv $CondaEnv
