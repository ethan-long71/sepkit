import sepkit


def test_public_api_is_importable():
    expected = {
        "stft",
        "istft",
        "ideal_ratio_mask",
        "complex_ratio_mask",
        "si_sdr",
        "evaluate_separation",
        "resolve_permutation",
        "OracleTFMaskSeparator",
        "mix_sources",
    }
    assert expected.issubset(set(sepkit.__all__))
    for name in expected:
        assert hasattr(sepkit, name)


def test_separator_is_callable_alias():
    # __call__ 应等价于 separate。
    import numpy as np

    from sepkit.simulation import mix_sources, tone

    scene = mix_sources(np.stack([tone(300.0, 0.2), tone(900.0, 0.2)]))
    sep = sepkit.OracleTFMaskSeparator(scene.sources, mask="irm")
    via_call = sep(scene.mixture)
    via_method = sep.separate(scene.mixture)
    assert np.allclose(via_call.sources, via_method.sources)
