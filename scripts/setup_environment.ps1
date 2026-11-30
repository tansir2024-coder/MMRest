# Run from PowerShell with an existing Python available on PATH.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
$previousInstallDir = $env:UV_PYTHON_INSTALL_DIR
try {
    $uvExecutable = Join-Path $projectRoot 'tmp/bootstrap/bin/uv.exe'
    if (-not (Test-Path -LiteralPath $uvExecutable)) {
        python -m pip install --target tmp/bootstrap 'uv==0.13.10' --disable-pip-version-check
        if ($LASTEXITCODE -ne 0) { throw 'Unable to install the project-local uv tool.' }
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.python'
    $projectPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $projectPython)) {
        & $uvExecutable venv --python 3.8.20 --seed .venv
        if ($LASTEXITCODE -ne 0) { throw 'Unable to create the virtual environment.' }
    }
    $pythonVersion = & $projectPython -c 'import platform; print(platform.python_version())'
    if ($pythonVersion -ne '3.8.20') {
        throw "Existing .venv uses Python $pythonVersion; expected 3.8.20. It has not been replaced."
    }
    if (Test-Path -LiteralPath 'requirements-lock.txt') {
        & $uvExecutable pip install --python $projectPython -r requirements-lock.txt
        if ($LASTEXITCODE -ne 0) { throw 'Locked dependency installation failed.' }
    } else {
        & $uvExecutable pip install --python $projectPython -r requirements-torch.txt
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
        & $uvExecutable pip install --python $projectPython -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'Core dependency installation failed.' }
    }
    & $uvExecutable pip check --python $projectPython
    if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
    & $projectPython scripts/check_environment.py
    if ($LASTEXITCODE -ne 0) { throw 'Environment execution checks failed.' }
} finally {
    $env:UV_PYTHON_INSTALL_DIR = $previousInstallDir
    Pop-Location
}
