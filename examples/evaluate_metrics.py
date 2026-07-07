"""示例：评估一组（含误差的）估计相对参考的分离质量。

演示 PIT 的置换感知评估——即使把估计顺序打乱，指标也不变。

运行：
    python examples/evaluate_metrics.py
"""

import numpy as np

from sepkit import evaluate_separation
from sepkit.simulation import harmonic, mix_sources, tone


def main() -> None:
    rng = np.random.default_rng(0)
    sr = 16000
    a = harmonic(200.0, 6, 1.0, sample_rate=sr)
    b = tone(1500.0, 1.0, sample_rate=sr)
    scene = mix_sources(np.stack([a, b]), snr_db=0.0)

    # 构造“带残留干扰”的估计。
    estimates = np.stack(
        [
            scene.sources[0] + 0.15 * scene.sources[1],
            scene.sources[1] + 0.15 * scene.sources[0],
        ]
    )
    # 故意打乱输出顺序 + 加一点噪声。
    shuffled = estimates[::-1] + 0.01 * rng.standard_normal(estimates.shape)

    report = evaluate_separation(shuffled, scene.sources, mixture=scene.mixture)
    print("best permutation:", report.permutation)
    print("SI-SDR  :", [round(v, 2) for v in report.si_sdr])
    print("SI-SDRi :", [round(v, 2) for v in report.si_sdri])
    print(
        "SDR/SIR/SAR:",
        [round(v, 2) for v in report.sdr],
        [round(v, 2) for v in report.sir],
        [round(v, 2) for v in report.sar],
    )


if __name__ == "__main__":
    main()
