#!/usr/bin/env bash
# No Python prerequisite. Official installer: https://docs.astral.sh/uv/reference/installer/
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
setup_args=("$@")
dry_run=false
check_only=false
help_only=false
while (($#)); do
    case "$1" in
        --device)
            if (($# < 2)); then echo '[ERROR] --device requires auto, cuda or cpu.' >&2; exit 1; fi
            case "$2" in auto|cuda|cpu) ;; *) echo '[ERROR] Invalid --device.' >&2; exit 1 ;; esac
            shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --check) check_only=true; shift ;;
        --help|-h) help_only=true; shift ;;
        *) echo "[ERROR] Unknown option: $1" >&2; exit 1 ;;
    esac
done
if $dry_run && $check_only; then echo '[ERROR] --dry-run and --check cannot be combined.' >&2; exit 1; fi
if $help_only; then
    echo 'Usage: bash setup.sh [--device auto|cuda|cpu] [--dry-run | --check]'
    echo 'Default: detect/install Python 3.11, create .venv, install GPU/CPU packages and verify.'
    echo 'NVIDIA GPU required: bash setup.sh --device cuda'
    echo 'Internet is needed for missing tools/packages. Source data must be copied separately.'
    exit 0
fi
if [[ ! -f "$repo_dir/requirements.txt" ]]; then echo '[ERROR] Run this from an ELS checkout.' >&2; exit 1; fi
if $dry_run; then
    echo '[DRY RUN] No files will be changed and nothing will be downloaded.'
    echo '1. Reuse uv or download uv 0.13.12 to .bootstrap/uv (no PATH changes).'
    echo '2. Check for 64-bit Python 3.11; if missing, install it into .bootstrap/python.'
    echo '3. Create/reuse Python 3.11 .venv and install requirements.txt + selected PyTorch build.'
    echo '4. Register els-abacus kernel inside .venv and verify imports and CPU/GPU computation.'
    exit 0
fi
if $check_only; then
    if [[ ! -x "$repo_dir/.venv/bin/python" ]]; then echo '[ERROR] .venv is missing; run setup first.' >&2; exit 1; fi
    exec "$repo_dir/.venv/bin/python" "$repo_dir/scripts/setup_env.py" "${setup_args[@]}"
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo '[ERROR] This bootstrap requires x86-64 Linux.' >&2; exit 1
fi
export UV_UNMANAGED_INSTALL="$repo_dir/.bootstrap/uv"
export UV_CACHE_DIR="$repo_dir/.bootstrap/cache"
export UV_PYTHON_INSTALL_DIR="$repo_dir/.bootstrap/python"
export UV_PYTHON_BIN_DIR="$repo_dir/.bootstrap/bin"
export UV_PYTHON_INSTALL_BIN=false
export UV_PYTHON_DOWNLOADS=automatic
uv_executable="$UV_UNMANAGED_INSTALL/uv"
if [[ ! -x "$uv_executable" ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv_executable="$(command -v uv)"
    else
        mkdir -p "$repo_dir/.bootstrap"
        installer="$repo_dir/.bootstrap/install-uv.sh"
        echo '[BOOTSTRAP] Downloading uv 0.13.12 from astral.sh...'
        if command -v curl >/dev/null 2>&1; then
            curl -fLsS --retry 3 https://astral.sh/uv/0.13.12/install.sh -o "$installer"
        elif command -v wget >/dev/null 2>&1; then
            wget -q https://astral.sh/uv/0.13.12/install.sh -O "$installer"
        else
            echo '[ERROR] curl or wget is required to download the installer.' >&2; exit 1
        fi
        sh "$installer"
        if [[ ! -x "$uv_executable" ]]; then echo '[ERROR] uv installation failed.' >&2; exit 1; fi
    fi
fi
export ELS_SETUP_UV="$uv_executable"
if ! python_path="$("$uv_executable" python find --system --no-python-downloads 3.11 2>/dev/null)"; then
    echo '[PYTHON] Python 3.11 not found; downloading a local installation...'
    "$uv_executable" python install 3.11 --no-bin
    python_path="$("$uv_executable" python find --system --no-python-downloads 3.11)"
fi
"$python_path" -c 'import sys; print("[PYTHON] " + sys.version.split()[0] + " - " + sys.executable); raise SystemExit(sys.version_info[:2] != (3,11) or sys.maxsize <= 2**32)'
exec "$python_path" "$repo_dir/scripts/setup_env.py" "${setup_args[@]}"
