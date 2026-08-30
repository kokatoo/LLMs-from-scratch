"""Smoke test: the package imports successfully."""


def test_package_imports():
    import llm

    assert llm.__file__.endswith("src/llm/__init__.py")
