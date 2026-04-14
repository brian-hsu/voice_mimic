$launcher = Join-Path (Resolve-Path "$PSScriptRoot\..") "Launch-VoiceMimic.ps1"
& $launcher @args
exit $LASTEXITCODE
