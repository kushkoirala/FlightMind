param([string]$Dir)
Get-ChildItem $Dir -Recurse -File | ForEach-Object {
    $sizeMB = [math]::Round($_.Length / 1MB, 2)
    Write-Host ("{0,10:N2} MB  {1}" -f $sizeMB, $_.FullName.Replace($Dir, ""))
}
