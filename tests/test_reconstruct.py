import numpy as np

from sepkit.dsp.stft import stft
from sepkit.masking import ideal_ratio_mask, reconstruct_waveforms
from sepkit.masking.masks import complex_ratio_mask
from sepkit.masking.reconstruct import apply_mask


def test_masks_sum_reconstructs_mixture():
    rng = np.random.default_rng(1)
    mixture = rng.standard_normal((8, 17)) + 1j * rng.standard_normal((8, 17))
    # 两个任意“源”，其掩蔽之和为 1 时应还原混合谱。
    sources = np.stack([mixture * 0.3, mixture * 0.7], axis=0)
    mask = ideal_ratio_mask(sources)
    est = apply_mask(mixture, mask)
    assert np.allclose(est.sum(axis=0), mixture, atol=1e-6)


def test_reconstruct_reuses_mixture_phase():
    n_fft, hop = 256, 64
    rng = np.random.default_rng(2)
    n = 4000
    src = np.stack(
        [rng.standard_normal(n), rng.standard_normal(n)], axis=0
    ).astype(np.float64)
    mixture_wav = src.sum(axis=0)
    mix_spec = stft(mixture_wav, n_fft=n_fft, hop_length=hop)
    src_spec = np.stack(
        [stft(s, n_fft=n_fft, hop_length=hop) for s in src], axis=0
    )
    mask = ideal_ratio_mask(src_spec)
    est = reconstruct_waveforms(
        mix_spec, mask, n_fft=n_fft, hop_length=hop, length=n
    )
    # 掩蔽之和为 1，重建之和应还原混合波形。
    assert np.max(np.abs(est.sum(axis=0) - mixture_wav)) < 1e-6


def test_complex_mask_recovers_sources_exactly():
    rng = np.random.default_rng(3)
    mixture = rng.standard_normal((6, 9)) + 1j * rng.standard_normal((6, 9))
    sources = np.stack([mixture * 0.25, mixture * 0.75], axis=0)
    cmask = complex_ratio_mask(sources, mixture)
    est = apply_mask(mixture, cmask)
    assert np.allclose(est, sources, atol=1e-6)
