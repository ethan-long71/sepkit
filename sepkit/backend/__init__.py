"""可选后端：把 sepkit 的核心思想桥接到其它数值库。

目前提供 PyTorch 后端下的置换不变 SI-SDR 损失，可直接用于模型训练。
若未安装 PyTorch，导入本模块中的函数时会抛出 :class:`BackendError`。
"""

from .torch_pit import pit_sisdr_loss, torch_si_sdr

__all__ = ["pit_sisdr_loss", "torch_si_sdr"]
