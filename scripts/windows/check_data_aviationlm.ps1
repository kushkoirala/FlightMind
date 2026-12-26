# Repo root, two levels above scripts/windows
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$files = Get-ChildItem (Join-Path $repoRoot "data\raw") -Recurse -File
$totalMB = 0
foreach ($f in $files) {
    $sizeMB = $f.Length / 1MB
    $totalMB += $sizeMB
    Write-Host ("{0,10:N2} MB  {1}" -f $sizeMB, $f.FullName)
}
Write-Host ""
Write-Host ("Total: {0:N2} MB across {1} files" -f $totalMB, $files.Count)
