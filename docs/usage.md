# 使用指南

## 安装

```bash
pip install sepkit            # 核心
pip install "sepkit[torch]"   # 附带 PyTorch 后端
```

## STFT 与完美重建

```python
import numpy as np
from sepkit import stft, istft

x = np.random.default_rng(0).standard_normal(16000)
spec = stft(x, n_fft=512, hop_length=128)          # (n_frames, 257) 复数
y = istft(spec, n_fft=512, hop_length=128, length=len(x))
assert np.max(np.abs(x - y)) < 1e-8                 # 满足 COLA 时完美重建
```

> 传入 `length` 以裁掉两端补零，得到与原始信号等长的结果。

## 理想掩蔽与 oracle 分离

```python
from sepkit import OracleTFMaskSeparator
from sepkit.simulation import mix_sources, harmonic, tone

scene = mix_sources(np.stack([harmonic(180, 6, 1.0), tone(1200, 1.0)]), snr_db=0.0)

for mask in ["ibm", "irm", "wiener", "psm", "cirm"]:
    sep = OracleTFMaskSeparator(scene.sources, mask=mask, n_fft=512, hop_length=128)
    est = sep.separate(scene.mixture).sources
    # cirm 是复数比值掩蔽，理论上可完美重建
```

各掩蔽的差异见 [design-notes.md](design-notes.md)。

## 置换不变的评估

分离网络的输出顺序是任意的。`evaluate_separation` 会先求最优置换，再逐项算指标：

```python
from sepkit import evaluate_separation

report = evaluate_separation(est, scene.sources, mixture=scene.mixture)
report.permutation      # 估计到参考的最优对应
report.mean_si_sdr      # 平均 SI-SDR
report.mean_si_sdri     # 平均 SI-SDR 提升（需要传 mixture）
report.sdr, report.sir, report.sar
```

## 直接使用 PIT

```python
from sepkit import resolve_permutation
from sepkit.metrics import si_sdr

result = resolve_permutation(est, ref, si_sdr, maximize=True)
result.permutation   # 最优置换
result.score         # 该置换下的平均指标
```

## PyTorch 后端训练损失

```python
import torch
from sepkit.backend import pit_sisdr_loss

est = model(mixture)                       # (batch, n_src, T)
loss = pit_sisdr_loss(est, references)     # 置换不变负 SI-SDR，可反向传播
loss.backward()
```

## 命令行

```bash
sepkit info                                       # 版本 + 可用掩蔽
sepkit simulate --out mix.wav --snr 0 --duration 2
sepkit evaluate --estimates e0.wav e1.wav \
                --references r0.wav r1.wav --mixture mix.wav
```
