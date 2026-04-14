param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

function Show-LaunchError {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Message
    )

    Write-Host $Message -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

try {
    $projectRoot = (Resolve-Path $PSScriptRoot).Path
    Set-Location $projectRoot

    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv was not found. Install uv first, then run 'uv sync'."
    }

    if (-not $env:COSYVOICE_MODEL_DIR) {
        $defaultModelDir = Join-Path $projectRoot "pretrained_models\CosyVoice-300M"
        if (Test-Path $defaultModelDir) {
            $env:COSYVOICE_MODEL_DIR = $defaultModelDir
        }
    }

    if ($DryRun) {
        Write-Host "Launcher check passed."
        Write-Host "Project root: $projectRoot"
        Write-Host "Command: uv run python -m voice_mimic_app.main"
        exit 0
    }

    Write-Host "Launching Voice Mimic MVP..."
    if ($env:COSYVOICE_PYTHON) {
        Write-Host "CosyVoice Python: $env:COSYVOICE_PYTHON"
    }
    if ($env:COSYVOICE_MODEL_DIR) {
        Write-Host "CosyVoice Model Dir: $env:COSYVOICE_MODEL_DIR"
    }

    & uv run python -m voice_mimic_app.main
    if ($LASTEXITCODE -ne 0) {
        throw "Voice Mimic exited with code $LASTEXITCODE."
    }
}
catch {
    Show-LaunchError $_.Exception.Message
}
