"""설치 환경에서 import와 작은 CPU/GPU 연산을 검증한다. 원천 데이터는 필요 없다."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    """CUDA 요청은 torch/XGBoost가 실제 GPU를 사용해야 성공 처리한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The ELS environment must use Python 3.11.")
    for name in ("numpy", "pandas", "scipy", "sklearn", "pyarrow", "yaml", "torch",
                 "lightgbm", "xgboost", "matplotlib", "ipykernel", "nbconvert", "jupyter_core"):
        module = importlib.import_module(name)
        print(f"[IMPORT] {name}: {getattr(module, '__version__', 'OK')}", flush=True)

    import numpy as np
    import torch
    import xgboost as xgb
    from jupyter_client.kernelspec import KernelSpecManager
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch cannot use it. Check the NVIDIA driver/GPU visibility."
        )
    x = torch.ones((32, 32), device=args.device)
    result = x @ x
    if not torch.allclose(result, torch.full_like(result, 32)):
        raise RuntimeError("Torch matrix multiplication failed.")
    if args.device == "cuda":
        torch.cuda.synchronize()
        print(f"[GPU] {torch.cuda.get_device_name(0)} / torch CUDA {torch.version.cuda}")

    rng = np.random.default_rng(0)
    features = rng.normal(size=(128, 4)).astype("float32")
    target = features[:, 0] + features[:, 1] ** 2
    model = xgb.XGBRegressor(
        n_estimators=2, max_depth=2, tree_method="hist", device=args.device
    ).fit(features, target)
    actual_device = json.loads(model.get_booster().save_config())["learner"]["generic_param"][
        "device"
    ]
    if args.device == "cuda" and not actual_device.startswith("cuda"):
        raise RuntimeError(f"XGBoost fell back to {actual_device}; check its GPU build and driver.")
    print(f"[XGBoost] {actual_device}")
    backend = "cpu"
    if args.device == "cuda":
        reasons = []
        for candidate in ("cuda", "gpu"):
            try:
                probe = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/probe_lightgbm.py"), candidate],
                    capture_output=True, text=True, errors="replace", timeout=120,
                )
                if probe.returncode == 0:
                    backend = candidate
                    break
                reasons.append(f"{candidate}: exit {probe.returncode}")
            except (OSError, subprocess.TimeoutExpired) as exc:
                reasons.append(f"{candidate}: {exc}")
        if backend == "cpu":
            warnings.warn("LightGBM GPU unavailable: " + "; ".join(reasons), RuntimeWarning)
    print(f"[LightGBM available backend] {backend}")
    spec = KernelSpecManager().get_kernel_spec("els-abacus")
    if Path(spec.argv[0]).resolve() != Path(sys.executable).resolve():
        raise RuntimeError("els-abacus kernel does not point to this environment.")
    import module.mc_engine
    import module.networks
    import model.benchmark
    print("[OK] Core imports, torch/XGBoost computation and notebook kernel passed.")
    print("Use this kernel for ELS. Model code must select the reported GPU backend to use it.")


if __name__ == "__main__":
    main()
