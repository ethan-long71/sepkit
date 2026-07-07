"""sepkit —— 多说话人语音分离工具包。

以 NumPy 为内核实现语音分离所需的信号处理、掩蔽、置换不变训练（PIT）
与分离质量评估。PyTorch 后端为可选依赖。
"""

from ._version import __version__

__all__ = ["__version__"]
