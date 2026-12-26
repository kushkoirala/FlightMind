# Repo root, two levels above scripts/windows
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$base = $repoRoot
$dirs = @(
    "data\raw\faa_tcds",
    "data\raw\faa_acs",
    "data\raw\faa_ads",
    "data\raw\asrs",
    "data\raw\metar",
    "data\raw\atc_transcripts",
    "data\raw\military_manuals",
    "data\raw\skybrary",
    "data\raw\nasa_ntrs",
    "data\raw\intl_accident_reports",
    "data\raw\aircraft_performance",
    "data\raw\wikipedia_aviation",
    "data\cleaned",
    "data\tokenized",
    "data\splits",
    "tokenizer",
    "model",
    "train",
    "eval",
    "inference",
    "docs",
    "scripts\process",
    "scripts\utils"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path (Join-Path $base $d) -Force | Out-Null
}
$count = (Get-ChildItem $base -Recurse -Directory).Count
Write-Host "Created $count directories total."
