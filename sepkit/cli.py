"""``sepkit`` 命令行接口。

子命令
------
- ``info``      : 打印版本与可用掩蔽类型。
- ``simulate``  : 合成一个双源混合场景并写成 WAV。
- ``evaluate``  : 对一组估计与参考 WAV 计算分离质量指标。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from . import __version__
from .io import read_wav, write_wav
from .masking.masks import available_masks
from .metrics.aggregate import evaluate_separation
from .simulation.mixer import mix_sources
from .simulation.signals import harmonic, tone


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sepkit", description="多说话人语音分离工具包")
    parser.add_argument("--version", action="version", version=f"sepkit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="打印版本与可用掩蔽")
    p_info.set_defaults(func=_cmd_info)

    p_sim = sub.add_parser("simulate", help="合成双源混合并保存")
    p_sim.add_argument("--out", required=True, help="输出混合 WAV 路径")
    p_sim.add_argument("--sr", type=int, default=16000, help="采样率")
    p_sim.add_argument("--duration", type=float, default=2.0, help="时长（秒）")
    p_sim.add_argument("--snr", type=float, default=0.0, help="目标源相对干扰的 SNR(dB)")
    p_sim.set_defaults(func=_cmd_simulate)

    p_eval = sub.add_parser("evaluate", help="评估分离质量")
    p_eval.add_argument("--estimates", nargs="+", required=True, help="估计源 WAV")
    p_eval.add_argument("--references", nargs="+", required=True, help="参考源 WAV")
    p_eval.add_argument("--mixture", help="可选的混合 WAV，用于计算 SI-SDRi")
    p_eval.set_defaults(func=_cmd_evaluate)

    return parser


def _cmd_info(args: argparse.Namespace) -> int:
    print(f"sepkit {__version__}")
    print("masks:", ", ".join(available_masks()) + ", cirm")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    a = harmonic(180.0, 6, args.duration, sample_rate=args.sr)
    b = tone(1200.0, args.duration, sample_rate=args.sr)
    scene = mix_sources(np.stack([a, b], axis=0), snr_db=args.snr)
    write_wav(args.out, scene.mixture, sample_rate=args.sr)
    print(f"wrote mixture -> {args.out} ({scene.mixture.shape[0]} samples @ {args.sr} Hz)")
    return 0


def _load_sources(paths: list[str]) -> np.ndarray:
    waves = [read_wav(p)[0] for p in paths]
    length = min(w.shape[-1] for w in waves)
    return np.stack([np.atleast_1d(w)[..., :length] for w in waves], axis=0)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    estimates = _load_sources(args.estimates)
    references = _load_sources(args.references)
    mixture = read_wav(args.mixture)[0] if args.mixture else None
    if mixture is not None:
        mixture = mixture[: references.shape[-1]]
    report = evaluate_separation(estimates, references, mixture=mixture)
    print(f"permutation: {report.permutation}")
    print(f"SI-SDR (dB): {[round(v, 2) for v in report.si_sdr]}")
    if report.si_sdri:
        print(f"SI-SDRi(dB): {[round(v, 2) for v in report.si_sdri]}")
    print(f"SDR (dB):    {[round(v, 2) for v in report.sdr]}")
    print(f"SIR (dB):    {[round(v, 2) for v in report.sir]}")
    print(f"SAR (dB):    {[round(v, 2) for v in report.sar]}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
