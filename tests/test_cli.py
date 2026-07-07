import numpy as np

from sepkit.cli import main
from sepkit.io import read_wav, write_wav
from sepkit.simulation.mixer import mix_sources
from sepkit.simulation.signals import harmonic, tone


def test_info_command(capsys):
    rc = main(["info"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sepkit" in out
    assert "irm" in out


def test_simulate_writes_wav(tmp_path):
    out = str(tmp_path / "mix.wav")
    rc = main(["simulate", "--out", out, "--duration", "0.5", "--sr", "8000"])
    assert rc == 0
    data, sr = read_wav(out)
    assert sr == 8000
    assert data.shape[0] == 4000


def test_evaluate_command(tmp_path, capsys):
    sr = 16000
    a = harmonic(200.0, 6, 1.0, sample_rate=sr)
    b = tone(1500.0, 1.0, sample_rate=sr)
    scene = mix_sources(np.stack([a, b], axis=0), snr_db=0.0)

    ref_paths = []
    for i, s in enumerate(scene.sources):
        p = str(tmp_path / f"ref{i}.wav")
        write_wav(p, s, sample_rate=sr)
        ref_paths.append(p)
    mix_path = str(tmp_path / "mix.wav")
    write_wav(mix_path, scene.mixture, sample_rate=sr)

    # 用参考本身作为“完美估计”，评估应能跑通并给出高 SI-SDR。
    rc = main(
        ["evaluate", "--estimates", *ref_paths, "--references", *ref_paths, "--mixture", mix_path]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "SI-SDR" in out
    assert "SDR" in out
