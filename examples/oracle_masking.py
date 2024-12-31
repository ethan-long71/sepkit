"""示例：用理想掩蔽做 oracle 分离，并比较不同掩蔽的上界。

运行：
    python examples/oracle_masking.py
"""

import numpy as np

from sepkit import OracleTFMaskSeparator, evaluate_separation
from sepkit.simulation import harmonic, mix_sources, tone


def main() -> None:
    sr = 16000
    # 两个“说话人”：谐波复合音 + 单频音。
    a = harmonic(180.0, n_harmonics=6, duration=1.5, sample_rate=sr)
    b = tone(1200.0, duration=1.5, sample_rate=sr)
    scene = mix_sources(np.stack([a, b]), snr_db=0.0)

    print(f"{'mask':>8} | {'SI-SDRi(dB)':>12} | {'SDR(dB)':>8}")
    print("-" * 36)
    for mask in ["ibm", "irm", "wiener", "psm", "cirm"]:
        sep = OracleTFMaskSeparator(scene.sources, mask=mask, n_fft=512, hop_length=128)
        est = sep.separate(scene.mixture).sources
        report = evaluate_separation(est, scene.sources, mixture=scene.mixture)
        print(f"{mask:>8} | {report.mean_si_sdri:12.2f} | {np.mean(report.sdr):8.2f}")


if __name__ == "__main__":
    main()
