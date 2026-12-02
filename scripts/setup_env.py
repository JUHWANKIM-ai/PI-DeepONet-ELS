"""Windows/Linux 서버의 ELS 가상환경을 준비한다. 부트스트랩에는 표준 라이브러리만 사용."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
TORCH_VERSION = "2.9.1"
KERNEL = "els-abacus"  # 기존 노트북의 kernelspec 이름과 일치한다.


def run(command: list[str], dry_run: bool = False) -> None:
    """명령을 루트에서 실행하고 실패 즉시 중단한다. dry_run은 명령만 출력한다."""
    print("+ " + subprocess.list2cmdline([str(part) for part in command]), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def nvidia_available() -> bool:
    """nvidia-smi 또는 현재 Python의 torch로 NVIDIA GPU 가시성을 확인한다."""
    candidates = [shutil.which("nvidia-smi")]
    if os.name == "nt":
        candidates += [
            str(Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe"),
            str(Path(os.environ.get("ProgramFiles", "C:/Program Files"))
                / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"),
        ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            result = subprocess.run(
                [candidate, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import torch; raise SystemExit(not torch.cuda.is_available())"],
            capture_output=True, timeout=30,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def installation_commands(device: str, base_python: str) -> list[list[str]]:
    """CPU/CUDA를 명시적으로 고정해 requirements 설치가 torch 빌드를 바꾸지 않게 한다."""
    build = "cu128" if device == "cuda" else "cpu"
    uv = os.environ.get("ELS_SETUP_UV")
    create = (
        [uv, "venv", "--python", base_python, "--seed", str(VENV)]
        if uv else [base_python, "-m", "venv", str(VENV)]
    )
    return [
        create,
        [str(PYTHON), "-m", "pip", "install", "--upgrade", "pip"],
        [str(PYTHON), "-m", "pip", "install", f"torch=={TORCH_VERSION}+{build}",
         "--index-url", f"https://download.pytorch.org/whl/{build}"],
        [str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        [str(PYTHON), "-m", "ipykernel", "install", "--prefix", str(VENV),
         "--name", KERNEL, "--display-name", "Python (ELS)"],
        [str(PYTHON), "-c", "from util.file_manager import ensure_dirs; ensure_dirs()"],
    ]


def verify(device: str, dry_run: bool = False) -> None:
    """패키지 일관성과 실제 연산을 별도 프로세스에서 확인한다."""
    run([str(PYTHON), "-m", "pip", "check"], dry_run)
    run([str(PYTHON), str(ROOT / "scripts/check_env.py"), "--device", device], dry_run)


def report_data() -> None:
    """Git에 없는 원천 데이터는 설치 성공과 구분해 안내한다."""
    for relative in ("data/raw", "data/share_underlyings_v2"):
        path = ROOT / relative
        populated = path.is_dir() and any(p.is_file() for p in path.rglob("*"))
        print(f"[{'FOUND' if populated else 'MISSING'}] {relative}")
    print(
        "Source data is not downloaded by setup. "
        "Copy both source directories before running notebooks."
    )


def main() -> int:
    """설치, 설치 계획 출력, 기존 환경 확인을 제공한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="auto: prefer NVIDIA GPU; cuda: require working CUDA; cpu: CPU build")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="print commands without changing files"
    )
    mode.add_argument(
        "--check", action="store_true", help="verify an existing .venv without installing"
    )
    args = parser.parse_args()
    if platform.system() not in ("Windows", "Linux") or platform.machine().lower() not in (
        "amd64", "x86_64",
    ):
        parser.error("This bootstrap targets 64-bit x86 Windows/Linux servers.")
    device = args.device
    if device == "auto":
        device = "cuda" if nvidia_available() else "cpu"
    print(f"Repository: {ROOT}\nSelected device: {device}", flush=True)
    if args.device == "auto" and device == "cpu":
        print("[INFO] No visible NVIDIA GPU detected. Use --device cuda to require CUDA.")

    if args.check:
        if not PYTHON.is_file():
            parser.error(".venv is missing; run setup first.")
        verify(device)
    else:
        if not args.dry_run and sys.version_info[:2] != (3, 11):
            parser.error("Run setup.bat / bash setup.sh to detect and install Python 3.11 automatically.")
        if not args.dry_run and VENV.exists():
            if not PYTHON.is_file():
                parser.error(".venv exists but has no Python. Rename it and retry.")
            result = subprocess.run(
                [str(PYTHON), "-c",
                 "import sys; raise SystemExit(sys.version_info[:2] != (3, 11))"],
                cwd=ROOT,
            )
            if result.returncode:
                parser.error("Existing .venv must use Python 3.11. Rename it and retry.")
        base_python = sys.executable if sys.version_info[:2] == (3, 11) else "<Python 3.11>"
        commands = installation_commands(device, base_python)
        for index, command in enumerate(commands):
            if index == 0 and VENV.exists():
                continue
            run(command, args.dry_run)
        verify(device, args.dry_run)
        if args.dry_run:
            print("[DRY RUN] Creation requires Python 3.11; no packages or files were changed.")
            return 0
    report_data()
    print("[OK] Environment ready. Run notebooks 0 -> 1 -> 2 -> 3 with kernel els-abacus.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] Setup stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
