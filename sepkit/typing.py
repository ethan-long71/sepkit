"""共享的类型别名。

集中放置以便在各模块间保持一致，也方便未来切换后端时统一调整。
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# 一维（或多维）实数波形 / 频谱幅度。
FloatArray = npt.NDArray[np.floating]
# 复数短时傅里叶谱。
ComplexArray = npt.NDArray[np.complexfloating]
# 任意数值数组。
Array = npt.NDArray[np.number]

__all__ = ["FloatArray", "ComplexArray", "Array"]
