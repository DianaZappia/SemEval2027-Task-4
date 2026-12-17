param(
    [double]$Hours = 7,
    [string]$Endpoint = "http://localhost:11435",
    [string]$Primary = "qwen2.5:14b",
    [string]$Secondary = "qwen2.5:7b",
    [ValidateSet("all","A","B","C","D","E","F","G","H","I")]
    [string]$Phase = "all",
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$py = ".\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$extra = @()
if ($CheckOnly) { $extra += "--check-only" }
& $py -B -u -X utf8 -m prototypes.japanese.scripts.campaign --hours $Hours --endpoint $Endpoint --primary $Primary --secondary $Secondary --phase $Phase @extra
exit $LASTEXITCODE
