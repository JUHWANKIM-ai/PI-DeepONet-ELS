"""LightGBM 네이티브 GPU 초기화가 실패해도 호출자 프로세스는 보호한다."""
import argparse


def main() -> None:
    """CUDA/OpenCL 백엔드에서 분할이 발생하는 작은 모델을 실제 학습한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cuda", "gpu"))
    args = parser.parse_args()
    import lightgbm as lgb
    import numpy as np

    features = np.random.default_rng(0).normal(size=(128, 4))
    target = features[:, 0] + features[:, 1] ** 2
    lgb.LGBMRegressor(
        device_type=args.backend, n_estimators=2, num_leaves=4, max_bin=63,
        min_child_samples=2, verbosity=-1, n_jobs=1,
    ).fit(features, target)


if __name__ == "__main__":
    main()
