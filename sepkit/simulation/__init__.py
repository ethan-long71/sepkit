"""离线数据合成：单源信号与多说话人混合。"""

from .mixer import Mixture, mix_sources
from .signals import chirp, harmonic, tone, white_noise

__all__ = [
    "tone",
    "harmonic",
    "chirp",
    "white_noise",
    "mix_sources",
    "Mixture",
]
