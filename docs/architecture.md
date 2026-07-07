# 架构

sepkit 按“信号处理 → 掩蔽 → 分离 → 评估”的流水线组织，各层职责单一、相互解耦。
核心只依赖 NumPy；PyTorch 后端是完全可选的旁路。

## 模块划分

```
sepkit/
├── dsp/            信号处理内核
│   ├── window.py       窗函数与 COLA 判定
│   ├── framing.py      分帧与重叠相加
│   └── stft.py         STFT / iSTFT（加权重叠相加，完美重建）
├── masking/        时频掩蔽
│   ├── masks.py        IBM / IRM / 维纳 / PSM / cIRM
│   └── reconstruct.py  掩蔽作用与逆 STFT 重建
├── separation/     分离器
│   ├── base.py         Separator 抽象基类与 SeparationResult
│   └── tf_mask.py      OracleTFMaskSeparator
├── pit/            置换不变训练
│   ├── permutations.py 置换枚举与暴力最优解
│   ├── hungarian.py    纯 NumPy 匈牙利算法
│   └── criterion.py    逐对指标矩阵 + 最优置换调度
├── metrics/        分离质量评估
│   ├── sisdr.py        SI-SDR / SI-SDRi / SNR
│   ├── bss_eval.py     SDR / SIR / SAR 分解
│   └── aggregate.py    置换感知的整体评估
├── simulation/     离线数据合成
│   ├── signals.py      正弦 / 谐波 / 扫频 / 噪声
│   └── mixer.py        按目标 SNR 混合
├── backend/        可选 PyTorch 后端
│   └── torch_pit.py    可微分置换不变 SI-SDR 损失
├── io/             WAV 读写
└── cli.py          命令行入口
```

## 典型数据流

```
sources (n_src, T)                      参考源
   │  mix_sources(snr)
   ▼
mixture (T)                             混合波形
   │  stft
   ▼
mixture_spec (F, K)  ── masks ──▶  mask (n_src, F, K)
   │  apply_mask + istft
   ▼
estimates (n_src, T)                    估计源
   │  resolve_permutation + metrics
   ▼
EvaluationReport                        SI-SDR / SDR / SIR / SAR
```

## 设计原则

1. **NumPy 内核，零重型依赖**：核心路径只用 NumPy，保证安装轻、可复现、离线可跑。
2. **数组约定统一**：波形为 `(n_src, n_samples)`，频谱为 `(n_frames, n_freq)`，掩蔽多一维源。
3. **可选后端解耦**：PyTorch 仅出现在 `backend/`，缺失时不影响任何核心功能。
4. **oracle 优先**：先把“已知真值时的上界”做对做全，再谈数据驱动模型。
