# Repo root, two levels above scripts/windows
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
# Check overall data status
Write-Host "=== DATA COLLECTION STATUS ==="
Write-Host ""

$rawDir = Join-Path $repoRoot "data\raw"
$stats = Get-ChildItem $rawDir -Recurse -File | Measure-Object -Property Length -Sum
Write-Host ("Total files: " + $stats.Count)
Write-Host ("Total size:  " + [math]::Round($stats.Sum / 1MB, 1) + " MB")
Write-Host ""

# Per-directory breakdown
$dirs = Get-ChildItem $rawDir -Directory
foreach ($d in $dirs) {
    $dStats = Get-ChildItem $d.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum
    $sizeMB = if ($dStats.Sum) { [math]::Round($dStats.Sum / 1MB, 1) } else { 0 }
    Write-Host ("{0,8} MB  {1,5} files  {2}" -f $sizeMB, $dStats.Count, $d.Name)
}

Write-Host ""
Write-Host "=== FAA HANDBOOKS ==="
$hbDir = Join-Path $rawDir "faa_handbooks"
if (Test-Path $hbDir) {
    $pdfs = Get-ChildItem $hbDir -Filter "*.pdf" -ErrorAction SilentlyContinue
    $txts = Get-ChildItem (Join-Path $hbDir "text") -Filter "*.txt" -ErrorAction SilentlyContinue
    Write-Host ("PDFs: " + $pdfs.Count)
    Write-Host ("Text files: " + $txts.Count)
    foreach ($f in $pdfs) {
        Write-Host ("  {0,8:N1} MB  {1}" -f ($f.Length / 1MB), $f.Name)
    }
}

Write-Host ""
Write-Host "=== WIKIPEDIA ==="
$wikiDir = Join-Path $rawDir "wikipedia"
if (Test-Path $wikiDir) {
    Get-ChildItem $wikiDir -File -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host ("  {0,8:N1} MB  {1}" -f ($_.Length / 1MB), $_.Name)
    }
} else {
    Write-Host "  (no data yet)"
}

Write-Host ""
Write-Host "=== NTSB ==="
$ntsbDir = Join-Path $rawDir "ntsb"
if (Test-Path $ntsbDir) {
    Get-ChildItem $ntsbDir -File -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Host ("  {0,8:N1} MB  {1}" -f ($_.Length / 1MB), $_.Name)
    }
}
