"""sepkit 自定义异常。"""

from __future__ import annotations


class SepkitError(Exception):
    """所有 sepkit 异常的基类。"""


class ShapeError(SepkitError):
    """输入数组形状不满足要求时抛出。"""


class ConfigError(SepkitError):
    """参数配置非法时抛出，例如未知的窗类型或掩蔽类型。"""


class BackendError(SepkitError):
    """可选后端（如 PyTorch）不可用时抛出。"""


__all__ = ["SepkitError", "ShapeError", "ConfigError", "BackendError"]
