import numpy as np

from sepkit.metrics.aggregate import EvaluationReport, evaluate_separation
from sepkit.separation.tf_mask import OracleTFMaskSeparator
from sepkit.simulation.mixer import mix_sources
from sepkit.simulation.signals import harmonic, tone


def _scene(sr=16000):
    a = harmonic(200.0, 6, 1.0, sample_rate=sr)
    b = tone(1500.0, 1.0, sample_rate=sr)
    return mix_sources(np.stack([a, b], axis=0), snr_db=0.0)


def test_evaluate_reports_all_metrics():
    scene = _scene()
    sep = OracleTFMaskSeparator(scene.sources, mask="irm", n_fft=512, hop_length=128)
    est = sep.separate(scene.mixture).sources
    report = evaluate_separation(est, scene.sources, mixture=scene.mixture)

    assert isinstance(report, EvaluationReport)
    assert len(report.si_sdr) == 2
    assert len(report.sdr) == 2
    assert len(report.si_sdri) == 2
    assert report.mean_si_sdri > 0.0


def test_evaluate_handles_shuffled_estimates():
    scene = _scene()
    sep = OracleTFMaskSeparator(scene.sources, mask="wiener")
    est = sep.separate(scene.mixture).sources
    shuffled = est[::-1]
    report = evaluate_separation(shuffled, scene.sources, mixture=scene.mixture)
    # 置换不变：打乱顺序不应改变平均 SI-SDR。
    ref_report = evaluate_separation(est, scene.sources, mixture=scene.mixture)
    assert report.mean_si_sdr == np.asarray(ref_report.mean_si_sdr)


def test_evaluate_without_mixture_skips_improvement():
    scene = _scene()
    report = evaluate_separation(scene.sources, scene.sources)
    assert report.si_sdri == []
    assert report.mean_si_sdr > 60.0
