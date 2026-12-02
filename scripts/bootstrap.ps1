# Windows PowerShell 5.1+. No Python prerequisite; managed tools stay in .bootstrap/.
# Official installer: https://docs.astral.sh/uv/reference/installer/
$ErrorActionPreference = 'Stop'
$setupArguments = @($args)
$repoDirectory = Split-Path -Parent $PSScriptRoot

try {
    for ($index = 0; $index -lt $setupArguments.Count; $index++) {
        switch ($setupArguments[$index]) {
            '--device' {
                $index++
                if ($index -ge $setupArguments.Count -or $setupArguments[$index] -notin @('auto', 'cuda', 'cpu')) {
                    throw '--device requires auto, cuda or cpu.'
                }
            }
            '--dry-run' { }
            '--check' { }
            '--help' { }
            '-h' { }
            default { throw "Unknown option: $($setupArguments[$index])" }
        }
    }
    if ($setupArguments -contains '--dry-run' -and $setupArguments -contains '--check') {
        throw '--dry-run and --check cannot be combined.'
    }
    if ($setupArguments -contains '--help' -or $setupArguments -contains '-h') {
        Write-Host 'Usage: setup.bat [--device auto|cuda|cpu] [--dry-run | --check]'
        Write-Host 'Default: detect/install Python 3.11, create .venv, install GPU/CPU packages and verify.'
        Write-Host 'NVIDIA GPU required: setup.bat --device cuda'
        Write-Host 'Internet is needed for missing tools/packages. Source data must be copied separately.'
        exit 0
    }
    if (-not (Test-Path -LiteralPath (Join-Path $repoDirectory 'requirements.txt') -PathType Leaf)) {
        throw 'Keep setup.bat and scripts/ in the ELS repository containing requirements.txt.'
    }
    if ($setupArguments -contains '--dry-run') {
        Write-Host '[DRY RUN] No files will be changed and nothing will be downloaded.'
        Write-Host '1. Reuse uv or download uv 0.13.12 to .bootstrap/uv (no PATH changes).'
        Write-Host '2. Check for 64-bit Python 3.11; if missing, install it into .bootstrap/python.'
        Write-Host '3. Create/reuse Python 3.11 .venv and install requirements.txt + selected PyTorch build.'
        Write-Host '4. Register els-abacus kernel inside .venv and verify imports and CPU/GPU computation.'
        exit 0
    }
    $environmentPython = Join-Path $repoDirectory '.venv\Scripts\python.exe'
    if ($setupArguments -contains '--check') {
        if (-not (Test-Path -LiteralPath $environmentPython -PathType Leaf)) {
            throw '.venv is missing; run setup.bat first.'
        }
        & $environmentPython (Join-Path $PSScriptRoot 'setup_env.py') @setupArguments
        exit $LASTEXITCODE
    }
    if (-not [Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -eq 'ARM64') {
        throw 'This bootstrap requires x86-64 Windows.'
    }
    $bootstrapDirectory = Join-Path $repoDirectory '.bootstrap'
    $env:UV_UNMANAGED_INSTALL = Join-Path $bootstrapDirectory 'uv'
    $env:UV_CACHE_DIR = Join-Path $bootstrapDirectory 'cache'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $bootstrapDirectory 'python'
    $env:UV_PYTHON_BIN_DIR = Join-Path $bootstrapDirectory 'bin'
    $env:UV_PYTHON_INSTALL_BIN = 'false'
    $env:UV_PYTHON_INSTALL_REGISTRY = 'false'
    $env:UV_PYTHON_DOWNLOADS = 'automatic'
    $uvExecutable = Join-Path $env:UV_UNMANAGED_INSTALL 'uv.exe'
    if (-not (Test-Path -LiteralPath $uvExecutable -PathType Leaf)) {
        $existingUv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
        if ($existingUv) {
            $uvExecutable = $existingUv.Source
        } else {
            New-Item -ItemType Directory -Path $bootstrapDirectory -Force | Out-Null
            $installer = Join-Path $bootstrapDirectory 'install-uv.ps1'
            Write-Host '[BOOTSTRAP] Downloading uv 0.13.12 from astral.sh...'
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -UseBasicParsing -Uri 'https://astral.sh/uv/0.13.12/install.ps1' -OutFile $installer
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $installer
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $uvExecutable -PathType Leaf)) {
                throw 'uv installation failed. Check the network connection and directory permissions.'
            }
        }
    }
    $env:ELS_SETUP_UV = $uvExecutable
    $ErrorActionPreference = 'Continue'
    $pythonPath = & $uvExecutable python find --system --no-python-downloads 3.11 2>$null
    $findExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($findExitCode -ne 0) {
        Write-Host '[PYTHON] Python 3.11 not found; downloading a local installation...'
        & $uvExecutable python install 3.11 --no-bin
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 installation failed.' }
        $pythonPath = & $uvExecutable python find --system --no-python-downloads 3.11
        if ($LASTEXITCODE -ne 0) { throw 'Installed Python 3.11 could not be located.' }
    }
    $pythonPath = ([string]$pythonPath).Trim()
    & $pythonPath -c "import sys; print('[PYTHON] ' + sys.version.split()[0] + ' - ' + sys.executable); raise SystemExit(sys.version_info[:2] != (3,11) or sys.maxsize <= 2**32)"
    if ($LASTEXITCODE -ne 0) { throw 'Python must be 64-bit version 3.11.' }
    & $pythonPath (Join-Path $PSScriptRoot 'setup_env.py') @setupArguments
    exit $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine('[ERROR] ' + $_.Exception.Message)
    exit 1
}
