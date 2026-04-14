param(
    [string]$ProjectDir = "."
)

$ErrorActionPreference = "Stop"
$projectPath = Resolve-Path $ProjectDir

Set-Location $projectPath.Path

Write-Host "Syncing project environment with CUDA-enabled PyTorch via uv..."
uv sync --extra dev --extra neural

# Clean up stale torch metadata folders that can confuse importlib.metadata on Windows.
$sitePackages = Join-Path $projectPath.Path ".venv\Lib\site-packages"
if (Test-Path $sitePackages) {
    Get-ChildItem $sitePackages -Directory -Filter "torch-*.dist-info" | ForEach-Object {
        $metadataPath = Join-Path $_.FullName "METADATA"
        if (-not (Test-Path $metadataPath)) {
            Write-Host "Removing stale metadata folder: $($_.FullName)"
            Remove-Item -LiteralPath $_.FullName -Recurse -Force
        }
    }
}

Write-Host "Verifying CUDA availability..."
@'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_version", torch.version.cuda)
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        print("device", index, torch.cuda.get_device_name(index))
'@ | .\.venv\Scripts\python.exe -
