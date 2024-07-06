"""基于理想时频掩蔽的 oracle 分离器。

该分离器需要“真实的各源信号”来构造理想掩蔽，因此给出的是分离质量的
**上界**（oracle upper bound），常用于衡量掩蔽方案本身的天花板，以及为
数据驱动模型提供参照。
"""

from __future__ import annotations

import numpy as np

from ..dsp.stft import stft
from ..exceptions import ShapeError
from ..masking.masks import REAL_MASKS, complex_ratio_mask
from ..masking.reconstruct import reconstruct_waveforms
from ..typing import FloatArray
from .base import SeparationResult, Separator


class OracleTFMaskSeparator(Separator):
    """用真实源构造理想掩蔽，再作用到混合谱上的 oracle 分离器。

    Parameters
    ----------
    references:
        真实源波形，形状 ``(n_src, n_samples)``。
    mask:
        掩蔽类型，见 :data:`sepkit.masking.masks.REAL_MASKS`，或 ``"cirm"``
        使用复数比值掩蔽。
    n_fft, hop_length, window:
        STFT 参数。
    sample_rate:
        采样率。
    """

    def __init__(
        self,
        references: FloatArray,
        mask: str = "irm",
        *,
        n_fft: int = 512,
        hop_length: int | None = None,
        window: str = "hann",
        sample_rate: int = 16000,
    ) -> None:
        super().__init__(sample_rate=sample_rate)
        if references.ndim != 2:
            raise ShapeError(f"references must be 2-D, got {references.shape}")
        self.references = references
        self.mask = mask
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = window

    def _reference_specs(self) -> FloatArray:
        specs = [
            stft(ref, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window)
            for ref in self.references
        ]
        return np.stack(specs, axis=0)

    def separate(self, mixture: FloatArray) -> SeparationResult:
        if mixture.ndim != 1:
            raise ShapeError(f"mixture must be 1-D, got shape {mixture.shape}")
        mix_spec = stft(
            mixture, n_fft=self.n_fft, hop_length=self.hop_length, window=self.window
        )
        ref_specs = self._reference_specs()

        if self.mask == "cirm":
            mask = complex_ratio_mask(ref_specs, mix_spec)
        else:
            try:
                mask_fn = REAL_MASKS[self.mask]
            except KeyError as exc:
                raise ShapeError(f"unknown mask '{self.mask}'") from exc
            # PSM 需要混合谱作为额外参数。
            mask = (
                mask_fn(ref_specs, mix_spec)  # type: ignore[call-arg]
                if self.mask == "psm"
                else mask_fn(ref_specs)
            )

        sources = reconstruct_waveforms(
            mix_spec,
            mask,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            length=mixture.shape[0],
        )
        return SeparationResult(sources=sources, sample_rate=self.sample_rate)
