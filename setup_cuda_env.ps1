param([string]$CondaEnvironment = "")

# Preserve the caller's existing validated environment unless explicitly requested.
if ($CondaEnvironment) {
    conda activate $CondaEnvironment
}
if (-not $env:CONDA_PREFIX) {
    throw "Activate your Python/CUDA conda environment before running this script."
}

# Visual Studio configuration
$vsRoot = "C:\Program Files\Microsoft Visual Studio\18\Community"
$msvcVersion = "14.44.35207"
$msvc = "$vsRoot\VC\Tools\MSVC\$msvcVersion"
$msvcBin = "$msvc\bin\HostX64\x64"
$vcvars = "$vsRoot\VC\Auxiliary\Build\vcvarsall.bat"

# Validate installations
if (!(Test-Path "$msvcBin\cl.exe")) {
    throw "MSVC compiler not found"
}

if (!(Test-Path "$msvcBin\link.exe")) {
    throw "MSVC linker not found"
}

if (!(Test-Path $vcvars)) {
    throw "vcvarsall.bat not found"
}

# Initialize MSVC environment
$vcEnv = cmd.exe /d /c "call `"$vcvars`" x64 -vcvars_ver=$msvcVersion >nul && set"

if ($LASTEXITCODE -ne 0) {
    throw "MSVC environment initialization failed"
}

# Import compiler environment into PowerShell
foreach ($line in $vcEnv) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable(
            $matches[1], $matches[2], "Process"
        )
    }
}

# CUDA configuration
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
$env:CUDA_PATH = $env:CUDA_HOME

if (!(Test-Path "$env:CUDA_HOME\bin\nvcc.exe")) {
    throw "CUDA compiler not found"
}

$env:Path = "$msvcBin;$env:CUDA_HOME\bin;$env:Path"

# PyTorch extension configuration
$env:DISTUTILS_USE_SDK = "1"
$env:TORCH_CUDA_ARCH_LIST = "8.6"
$env:MAX_JOBS = "2"

# Standard-conforming MSVC preprocessor
Remove-Item Env:CL -ErrorAction SilentlyContinue

$env:NVCC_PREPEND_FLAGS = "-Xcompiler=/Zc:preprocessor"

# Separate cache for MSVC 14.44
$env:TORCH_EXTENSIONS_DIR = "$env:TEMP\isocline_infer_torch_ext_msvc1444"

# Verify configuration
Write-Host "`nIsocline Infer environment initialized" -ForegroundColor Green

Write-Host "`nMSVC Compiler:" -ForegroundColor Cyan
where.exe cl

Write-Host "`nMSVC Linker:" -ForegroundColor Cyan
where.exe link

Write-Host "`nCUDA Compiler:" -ForegroundColor Cyan
where.exe nvcc
nvcc --version

Write-Host "`nPyTorch Configuration:" -ForegroundColor Cyan
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"