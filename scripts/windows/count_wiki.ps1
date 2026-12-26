# Repo root, two levels above scripts/windows
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dir = Join-Path $repoRoot "data\raw\wikipedia_aviation\articles"
$files = Get-ChildItem $dir -Filter "*.txt" -ErrorAction SilentlyContinue
$count = ($files | Measure-Object).Count
$totalSize = ($files | Measure-Object -Property Length -Sum).Sum
$sizeMB = if ($totalSize) { [math]::Round($totalSize / 1MB, 1) } else { 0 }
Write-Host "Articles downloaded: $count"
Write-Host "Total size: $sizeMB MB"
