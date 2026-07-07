import numpy as np
import pytest

from sepkit.metrics.sisdr import si_sdr
from sepkit.pit.criterion import reorder, resolve_permutation
from sepkit.separation.tf_mask import OracleTFMaskSeparator
from sepkit.simulation.mixer import mix_sources
from sepkit.simulation.signals import harmonic, tone


def _two_speaker_scene(sr=16000):
    a = harmonic(180.0, 6, 1.0, sample_rate=sr)
    b = tone(1200.0, 1.0, sample_rate=sr)
    src = np.stack([a, b], axis=0)
    return mix_sources(src, snr_db=0.0)


@pytest.mark.parametrize("mask", ["irm", "wiener", "psm", "ibm"])
def test_oracle_masks_improve_si_sdr(mask):
    scene = _two_speaker_scene()
    sep = OracleTFMaskSeparator(scene.sources, mask=mask, n_fft=512, hop_length=128)
    result = sep.separate(scene.mixture)

    # 分离后（最优置换下）平均 SI-SDR 应显著高于直接用混合信号。
    matched = resolve_permutation(result.sources, scene.sources, si_sdr, maximize=True)
    baseline = 0.5 * (
        si_sdr(scene.mixture, scene.sources[0]) + si_sdr(scene.mixture, scene.sources[1])
    )
    assert matched.score > baseline + 3.0


def test_cirm_is_near_perfect():
    scene = _two_speaker_scene()
    sep = OracleTFMaskSeparator(scene.sources, mask="cirm", n_fft=512, hop_length=128)
    result = sep.separate(scene.mixture)
    matched = resolve_permutation(result.sources, scene.sources, si_sdr, maximize=True)
    # 复数掩蔽是理想上界，应几乎完美重建。
    assert matched.score > 30.0


def test_result_shape_and_reorder():
    scene = _two_speaker_scene()
    sep = OracleTFMaskSeparator(scene.sources, mask="irm")
    result = sep.separate(scene.mixture)
    assert result.n_sources == 2
    matched = resolve_permutation(result.sources, scene.sources, si_sdr)
    aligned = reorder(result.sources, matched.permutation)
    assert aligned.shape == scene.sources.shape
