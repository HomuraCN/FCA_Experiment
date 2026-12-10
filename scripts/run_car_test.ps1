param(
    [string]$WorkRoot = "C:\Users\WSQ\code\fca_work",
    [string]$Device = "cuda",
    [string]$CondaEnv = "normal"
)

& "$PSScriptRoot\run_windows_pipeline.ps1" `
    -WorkRoot $WorkRoot `
    -Datasets @("car") `
    -Device $Device `
    -CondaEnv $CondaEnv
