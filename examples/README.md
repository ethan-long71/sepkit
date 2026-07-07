# 示例

这些脚本都**不依赖任何外部数据集**，装好 sepkit 即可直接运行。

| 脚本 | 内容 |
|------|------|
| [`oracle_masking.py`](oracle_masking.py) | 比较 IBM/IRM/维纳/PSM/cIRM 五种理想掩蔽的分离上界 |
| [`evaluate_metrics.py`](evaluate_metrics.py) | 置换感知的分离质量评估（打乱顺序也不影响指标） |

运行：

```bash
pip install -e .
python examples/oracle_masking.py
python examples/evaluate_metrics.py
```

`oracle_masking.py` 的预期输出类似（数值随环境略有不同）：

```
    mask | SI-SDRi(dB) |  SDR(dB)
------------------------------------
     ibm |        ...  |     ...
     irm |        ...  |     ...
    cirm |        ...  |     ...   <- 复数掩蔽接近完美
```
