# Changelog

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [Unreleased]

## [0.1.0] - 2026-07-07

首个公开版本。

### Added
- DSP 内核：STFT / iSTFT，满足 COLA 的加权重叠相加与完美重建；窗函数与 COLA 判定。
- 理想时频掩蔽：IBM、IRM、维纳、相位敏感掩蔽（PSM）、复数比值掩蔽（cIRM）。
- `OracleTFMaskSeparator`：基于理想掩蔽的 oracle 分离器。
- 置换不变训练：逐对指标矩阵、暴力枚举与纯 NumPy 匈牙利算法、最优置换调度。
- 分离质量评估：SI-SDR、SI-SDRi、SNR，以及 bss_eval 风格的 SDR / SIR / SAR。
- 离线数据合成：正弦 / 谐波 / 扫频 / 噪声与按目标 SNR 的混合。
- 可选 PyTorch 后端：可微分的置换不变 SI-SDR 损失。
- 命令行工具：`sepkit info` / `simulate` / `evaluate`。
- WAV 读写、两个可运行示例、完整文档。

[Unreleased]: https://github.com/ethan-long71/sepkit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ethan-long71/sepkit/releases/tag/v0.1.0
