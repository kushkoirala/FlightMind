# Repo root, two levels above scripts/windows
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Get-ChildItem (Join-Path $repoRoot "data\raw\faa_handbooks") -Recurse -File | ForEach-Object {
    $sizeMB = $_.Length / 1MB
    Write-Host ("{0,10:N2} MB  {1}" -f $sizeMB, $_.Name)
}
