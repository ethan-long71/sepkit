# 贡献指南

感谢你愿意为 sepkit 出一份力！本项目希望保持“核心零重型依赖、可复现、易读”的风格。

## 开发环境

```bash
git clone https://github.com/ethan-long71/sepkit.git
cd sepkit
pip install -e ".[dev]"
pre-commit install
```

## 提交前请通过

```bash
ruff check .          # 静态检查
black --check .        # 代码风格
mypy                   # 类型检查
pytest --cov=sepkit    # 测试 + 覆盖率
```

CI 会在 Python 3.9–3.12 上跑同样的检查，请确保本地全绿再提 PR。

## 代码约定

- 核心路径**只依赖 NumPy**；任何第三方数值库（如 PyTorch）必须放在 `backend/`，
  且缺失时不影响核心功能。
- 波形约定 `(n_src, n_samples)`，频谱 `(n_frames, n_freq)`，掩蔽在最前面多一维源。
- 公共函数需有类型注解与 docstring；数学部分请在 docstring 里写清公式。
- 新功能务必配单元测试，尽量对拍已知数值或闭式解。

## 提交信息

推荐使用 [Conventional Commits](https://www.conventionalcommits.org/)（`feat:`、`fix:`、
`docs:` 等），但不强制。保持每个提交只做一件事。

## 报告问题

请附上可复现的最小脚本、期望行为与实际行为，以及 sepkit / NumPy / Python 版本。
