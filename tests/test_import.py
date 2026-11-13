"""Teste de fumaça: o pacote importa e expõe a versão."""

import segdoc


def test_import_and_version():
    assert isinstance(segdoc.__version__, str)
    assert segdoc.__version__ != ""