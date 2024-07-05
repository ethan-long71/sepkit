"""分离器的抽象基类与结果类型。"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from ..typing import FloatArray


@dataclass(frozen=True)
class SeparationResult:
    """一次分离的输出。

    Attributes
    ----------
    sources:
        估计出的各源波形，形状 ``(n_src, n_samples)``。
    sample_rate:
        采样率（Hz）。
    """

    sources: FloatArray
    sample_rate: int

    @property
    def n_sources(self) -> int:
        return int(self.sources.shape[0])


class Separator(abc.ABC):
    """所有分离器的公共接口。

    子类实现 :meth:`separate`，输入一维混合波形，返回 :class:`SeparationResult`。
    """

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate

    @abc.abstractmethod
    def separate(self, mixture: FloatArray) -> SeparationResult:
        """把混合波形分离为多个源。"""

    def __call__(self, mixture: FloatArray) -> SeparationResult:
        return self.separate(mixture)
