"""分离器：把混合波形分成多个源波形。"""

from .base import SeparationResult, Separator
from .tf_mask import OracleTFMaskSeparator

__all__ = ["Separator", "SeparationResult", "OracleTFMaskSeparator"]
