"""sepkit —— 多说话人语音分离工具包。

以 NumPy 为内核实现语音分离所需的信号处理、掩蔽、置换不变训练（PIT）
与分离质量评估。PyTorch 后端为可选依赖。

快速上手
--------
>>> import numpy as np
>>> from sepkit import mix_sources, OracleTFMaskSeparator, evaluate_separation
>>> from sepkit.simulation import harmonic, tone
>>> a = harmonic(180.0, 6, 1.0)
>>> b = tone(1200.0, 1.0)
>>> scene = mix_sources(np.stack([a, b]), snr_db=0.0)
>>> sep = OracleTFMaskSeparator(scene.sources, mask="irm")
>>> est = sep.separate(scene.mixture).sources
>>> report = evaluate_separation(est, scene.sources, mixture=scene.mixture)
>>> report.mean_si_sdri > 0
True
"""

from ._version import __version__
from .dsp import istft, stft
from .masking import (
    complex_ratio_mask,
    ideal_binary_mask,
    ideal_ratio_mask,
    phase_sensitive_mask,
    reconstruct_waveforms,
    wiener_mask,
)
from .metrics.aggregate import EvaluationReport, evaluate_separation
from .metrics.bss_eval import bss_eval_sources
from .metrics.sisdr import si_sdr, si_sdr_improvement, snr
from .pit import resolve_permutation
from .separation import OracleTFMaskSeparator, SeparationResult, Separator
from .simulation import Mixture, mix_sources

__all__ = [
    "__version__",
    # DSP
    "stft",
    "istft",
    # masking
    "ideal_binary_mask",
    "ideal_ratio_mask",
    "wiener_mask",
    "phase_sensitive_mask",
    "complex_ratio_mask",
    "reconstruct_waveforms",
    # metrics
    "si_sdr",
    "si_sdr_improvement",
    "snr",
    "bss_eval_sources",
    "evaluate_separation",
    "EvaluationReport",
    # pit
    "resolve_permutation",
    # separation
    "Separator",
    "SeparationResult",
    "OracleTFMaskSeparator",
    # simulation
    "mix_sources",
    "Mixture",
]
