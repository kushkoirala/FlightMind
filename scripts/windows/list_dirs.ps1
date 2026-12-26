param([string]$Dir)
Get-ChildItem $Dir -Directory | ForEach-Object {
    Write-Host $_.Name
}
