Get-ChildItem (Join-Path (Split-Path -Parent $PSScriptRoot) 'data\raw') -Directory | ForEach-Object {
    $count = (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object).Count
    $size = (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    $sizeMB = if ($size) { [math]::Round($size / 1MB, 1) } else { 0 }
    Write-Host ("{0,-25} {1,6} files  {2,10} MB" -f $_.Name, $count, $sizeMB)
}
