"""Testes da segmentação de palavras: equivalência exata com o código original da dissertação."""

import numpy as np
import pytest

import reference_original as ref
from segdoc.lines import segment_lines
from segdoc.words import segment_words
from synthetic import text_region


@pytest.fixture(scope="module")
def lines():
    """Linhas reais do pipeline (a partir de uma região sintética)."""
    found, _ = segment_lines(text_region(n_lines=3, seed=0))
    return found


def test_segment_words_matches_original(lines):
    for line in lines:
        ours = segment_words(line)
        theirs = ref.extrair_palavras(ref.processar_linha(line))
        assert len(ours) == len(theirs)
        for a, b in zip(ours, theirs):
            assert np.array_equal(a, b)


def test_finds_several_words(lines):
    counts = [len(segment_words(line)) for line in lines]
    assert max(counts) >= 3


def test_blank_line_has_no_words():
    assert segment_words(np.full((40, 300), 255, dtype=np.uint8)) == []


def test_unknown_parameter_is_rejected(lines):
    with pytest.raises(ValueError, match="desconhecidos"):
        segment_words(lines[0], num_seam=10)
