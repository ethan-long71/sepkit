import sepkit


def test_version_is_exposed():
    assert isinstance(sepkit.__version__, str)
    assert sepkit.__version__.count(".") >= 2
