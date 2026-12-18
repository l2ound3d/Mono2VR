# Create the Mono2VR venv, PyTorch CUDA 12.8 build, and caches.
# Everything goes under -LocalRoot (default: the project's .local folder).
# Keep the environment variable list in sync with mono2vr/paths.py.

[CmdletBinding()]
param(
    [string]$LocalRoot = ""
)

$ErrorActionPreference = "Stop"
$Project = Split-Path -Parent $PSScriptRoot
Set-Location $Project

if (-not $LocalRoot) {
    $LocalRoot = Join-Path $Project ".local"
}
if (-not [System.IO.Path]::IsPathRooted($LocalRoot)) {
    $LocalRoot = Join-Path $Project $LocalRoot
}
$LocalRoot = [System.IO.Path]::GetFullPath($LocalRoot)
$Drive = [System.IO.Path]::GetPathRoot($LocalRoot)
if ($Drive -match '^[Cc]:') {
    throw "Refusing to create the venv and caches on the Windows system drive. Pass -LocalRoot on another drive."
}

Write-Host "Project: $Project"
Write-Host "Local root: $LocalRoot"

New-Item -ItemType Directory -Force -Path $LocalRoot | Out-Null
$CacheMap = @{
    HF_HOME                 = Join-Path $LocalRoot "cache\huggingface"
    HUGGINGFACE_HUB_CACHE   = Join-Path $LocalRoot "cache\huggingface\hub"
    HF_HUB_CACHE            = Join-Path $LocalRoot "cache\huggingface\hub"
    TRANSFORMERS_CACHE      = Join-Path $LocalRoot "cache\huggingface\transformers"
    TORCH_HOME              = Join-Path $LocalRoot "cache\torch"
    XDG_CACHE_HOME          = Join-Path $LocalRoot "cache\xdg"
    PIP_CACHE_DIR           = Join-Path $LocalRoot "cache\pip"
    UV_CACHE_DIR            = Join-Path $LocalRoot "cache\uv"
    NUNIF_HOME              = Join-Path $LocalRoot "nunif"
    MPLCONFIGDIR            = Join-Path $LocalRoot "cache\matplotlib"
    TRITON_CACHE_DIR        = Join-Path $LocalRoot "cache\triton"
    TORCHINDUCTOR_CACHE_DIR = Join-Path $LocalRoot "cache\inductor"
    NUMBA_CACHE_DIR         = Join-Path $LocalRoot "cache\numba"
    KERAS_HOME              = Join-Path $LocalRoot "cache\keras"
    CUDA_CACHE_PATH         = Join-Path $LocalRoot "cache\cuda"
    TMP                     = Join-Path $LocalRoot "tmp"
    TEMP                    = Join-Path $LocalRoot "tmp"
    TMPDIR                  = Join-Path $LocalRoot "tmp"
    APPDATA                 = Join-Path $LocalRoot "appdata"
    LOCALAPPDATA            = Join-Path $LocalRoot "localappdata"
}
foreach ($Name in $CacheMap.Keys) {
    New-Item -ItemType Directory -Force -Path $CacheMap[$Name] | Out-Null
    Set-Item -Path "Env:$Name" -Value $CacheMap[$Name]
}
$env:MONO2VR_LOCAL = $LocalRoot
$env:PYTHONNOUSERSITE = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

$Utf8 = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText((Join-Path $LocalRoot ".mono2vr-local"), $LocalRoot + "`n", $Utf8)
[System.IO.File]::WriteAllText((Join-Path $Project ".mono2vr-local-root"), $LocalRoot + "`n", $Utf8)

Write-Host "== git submodules"
git submodule update --init
if ($LASTEXITCODE -ne 0) {
    throw "git submodule update failed. Clone with --recurse-submodules, or install git and retry."
}

function Find-Python311 {
    $Tries = @(
        @{ Command = "py"; Args = @("-3.12") },
        @{ Command = "py"; Args = @("-3.11") },
        @{ Command = "py"; Args = @("-3") },
        @{ Command = "python"; Args = @() }
    )
    foreach ($Try in $Tries) {
        if (-not (Get-Command $Try.Command -ErrorAction SilentlyContinue)) {
            continue
        }
        & $Try.Command @($Try.Args) -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)"
        if ($LASTEXITCODE -eq 0) {
            $script:PyCommand = $Try.Command
            $script:PyPrefix = @($Try.Args)
            return $true
        }
    }
    return $false
}

if (-not (Find-Python311)) {
    throw "Python 3.11 or newer was not found. Install it, then run this script again."
}
Write-Host "== venv"
$Venv = Join-Path $LocalRoot "venv"
& $PyCommand @PyPrefix -m venv $Venv
if ($LASTEXITCODE -ne 0) { throw "Could not create the venv." }
$VenvPy = Join-Path $Venv "Scripts\python.exe"

Write-Host "== pip"
& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

Write-Host "== PyTorch cu128"
& $VenvPy -m pip install "torch>=2.7" torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "The CUDA 12.8 PyTorch install failed." }

Write-Host "== nunif requirements"
& $VenvPy -m pip install --upgrade-strategy only-if-needed -r (Join-Path $Project "third_party\nunif\requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "nunif requirements failed." }

Write-Host "== Depth Pro 2"
& $VenvPy -m pip install --upgrade-strategy only-if-needed -e (Join-Path $Project "third_party\ml-depth-pro-2")
if ($LASTEXITCODE -ne 0) {
    throw "Depth Pro 2 failed to install. Upstream documents Linux and Apple silicon; this is the Windows check."
}

Write-Host "== Mono2VR"
& $VenvPy -m pip install --upgrade-strategy only-if-needed -e ".[dev]"
if ($LASTEXITCODE -ne 0) { throw "Mono2VR install failed." }

Write-Host "== timm pin"
& $VenvPy -m pip install "timm>=1.0.30,<1.1"
if ($LASTEXITCODE -ne 0) { throw "Could not pin timm to the 1.0 series Depth Pro 2 expects." }

Write-Host "== torch check"
& $VenvPy -c "import torch; from packaging.version import Version; v = Version(torch.__version__.split('+')[0]); cuda = torch.version.cuda or ''; assert v >= Version('2.7'), torch.__version__; assert cuda.startswith('12.8'), cuda; print(torch.__version__, cuda)"
if ($LASTEXITCODE -ne 0) {
    throw "Torch is not the CUDA 12.8 build. A later pip install may have replaced it. Delete the venv folder and run setup again."
}

$Site = (& $VenvPy -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
Copy-Item -Force (Join-Path $Project "scripts\sitecustomize.py") (Join-Path $Site "sitecustomize.py")

Write-Host "== TensorRT 11.5 (optional CUDA acceleration)"
& $VenvPy -m pip install --upgrade-strategy only-if-needed tensorrt-cu12 onnx onnxscript
if ($LASTEXITCODE -ne 0) {
    Write-Warning "TensorRT 11.5 could not be installed; Mono2VR will automatically fall back to PyTorch."
}

Write-Host "== inpaint weights"
& $VenvPy -c "from mono2vr.inpaint_cache import ensure_inpaint_weights; ensure_inpaint_weights()"
if ($LASTEXITCODE -ne 0) {
    throw "Could not download the forward_inpaint weights into the local nunif cache."
}

Write-Host ""
Write-Host "Setup finished."
Write-Host "GUI:  .\Mono2VR.bat"
Write-Host "CLI:  .\scripts\run-cli.ps1 -i INPUT -o OUTPUT --backend DP2_S --preview-seconds 5"
Write-Host "Tests: & `"$VenvPy`" -m pytest"
