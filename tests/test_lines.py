"""Testes da segmentação de linhas: equivalência exata com o código original da dissertação."""

import numpy as np
import pytest

import reference_original as ref
from segdoc.lines import estimate_binarization_params, horizontal_seam, segment_lines
from synthetic import text_region


@pytest.mark.parametrize("shape", [(1, 5), (2, 7), (13, 40), (37, 300)])
def test_horizontal_seam_matches_original(shape):
    energy = np.random.default_rng(sum(shape)).random(shape)
    assert np.array_equal(horizontal_seam(energy), ref.encontrar_seam_horizontal(energy))


def test_horizontal_seam_with_ties_matches_original():
    energy = np.ones((6, 20))                      # empates em todo lugar: testa o argmin
    assert np.array_equal(horizontal_seam(energy), ref.encontrar_seam_horizontal(energy))


def test_binarization_params_match_original():
    gray = text_region(seed=3)[:, :, 0]
    assert estimate_binarization_params(gray) == ref.estimar_parametros_binarizacao(gray)


@pytest.mark.parametrize("seed, irregular", [(0, False), (1, True)])
def test_segment_lines_matches_original(seed, irregular):
    region = text_region(seed=seed, irregular_mask=irregular)
    lines, viz = segment_lines(region)
    ref_lines, ref_viz = ref.pipeline_linhas(region)

    assert len(lines) == len(ref_lines)
    for ours, theirs in zip(lines, ref_lines):
        assert np.array_equal(ours, theirs)
    assert np.array_equal(viz, ref_viz)


def test_finds_the_text_lines():
    lines, _ = segment_lines(text_region(n_lines=4, seed=0))
    assert len(lines) >= 4                          # uma por linha escrita (+ margens possíveis)
    assert all(line.dtype == np.uint8 and line.shape[1] == 850 for line in lines)
