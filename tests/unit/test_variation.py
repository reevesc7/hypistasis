import math
import numpy as np
import pytest

from hypistasis.variation import (
    FlattenOp,
    crossover,
    crossover_pipeline,
    gaussian_mut_pipeline,
    mutation,
    normalization,
    selection,
)


def test_crossover_asymmetric_and_symmetric():
    p1 = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    p2 = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    mask = np.array([[True, False, False], [False, True, True]])

    c1 = crossover.crossover(p1, p2, mask, symmetric=False)
    assert c1.shape == (2, 3)
    assert np.allclose(c1[0], [0.9, 0.2, 0.3])
    assert np.allclose(c1[1], [0.4, 0.5, 0.4])

    both = crossover.crossover(p1, p2, mask, symmetric=True)
    assert both.shape == (2, 2, 3)
    assert np.allclose(both[0, 0], [0.9, 0.2, 0.3])
    assert np.allclose(both[0, 1], [0.1, 0.8, 0.7])
    assert np.allclose(both[1, 0], [0.4, 0.5, 0.4])
    assert np.allclose(both[1, 1], [0.6, 0.5, 0.6])


def test_gaussian_mutation_respects_mask_and_rng():
    geno = np.full((4, 5), 0.5)
    mask = np.zeros((4, 5), dtype=bool)
    mask[:, 0] = True

    m1 = mutation.gaussian_mut(geno, mask, sigma=0.1, rng=7)
    m2 = mutation.gaussian_mut(geno, mask, sigma=0.1, rng=7)
    assert np.array_equal(m1, m2)

    # Unmasked genes remain untouched
    assert np.all(m1[:, 1:] == 0.5)
    # Masked genes vary around 0.5
    assert not np.all(m1[:, 0] == 0.5)


def test_reflect_normalize_bounds_and_reflection():
    below_1 = math.nextafter(1.0, 0.0)
    raw = np.array([-0.25, 0.0, 0.4, 1.0, 1.25, 2.0, 2.2, 10.0])
    normed = normalization.reflect_normalize(raw)

    assert np.all((normed >= 0.0) & (normed < 1.0))
    assert normed[0] == pytest.approx(0.25)
    assert normed[1] == pytest.approx(0.0)
    assert normed[2] == pytest.approx(0.4)
    assert normed[3] == pytest.approx(1.0)
    assert normed[4] == pytest.approx(0.75)
    assert normed[5] == pytest.approx(0.0)
    assert normed[6] == pytest.approx(0.2)
    assert normed[7] <= below_1


def test_flatten_groups_no_interleave():
    # Shape (batch=2, pairs=3, children=2, genes=4)
    groups = np.arange(2 * 3 * 2 * 4, dtype=float).reshape(2, 3, 2, 4) / 100.0
    flat_grouped = normalization.flatten_groups(groups, interleave=False)
    assert flat_grouped.shape == (2, 6, 4)
    # Child 0 from each pair comes first, then child 1 from each pair
    assert np.array_equal(flat_grouped[0, 0], groups[0, 0, 0])
    assert np.array_equal(flat_grouped[0, 1], groups[0, 1, 0])
    assert np.array_equal(flat_grouped[0, 2], groups[0, 2, 0])
    assert np.array_equal(flat_grouped[0, 3], groups[0, 0, 1])


def test_flatten_groups_interleave():
    # Shape (batch=2, pairs=3, children=2, genes=4)
    groups = np.arange(2 * 3 * 2 * 4, dtype=float).reshape(2, 3, 2, 4) / 100.0
    flat_interleaved = normalization.flatten_groups(groups, interleave=True)
    assert flat_interleaved.shape == (2, 6, 4)
    # Pair 0's two children come first, then pair 1's, etc.
    assert np.array_equal(flat_interleaved[0, 0], groups[0, 0, 0])
    assert np.array_equal(flat_interleaved[0, 1], groups[0, 0, 1])
    assert np.array_equal(flat_interleaved[0, 2], groups[0, 1, 0])
    assert np.array_equal(flat_interleaved[0, 3], groups[0, 1, 1])


def test_flatten_groups_2d_input_unchanged():
    two_d = np.ones((3, 4)) - 1e-16
    assert np.array_equal(normalization.flatten_groups(two_d), two_d)


def test_selection_operators():
    p_mask = selection.p_select_genes(0.0, (5, 10), rng=1)
    assert p_mask.dtype == bool
    assert p_mask.shape == (5, 10)
    assert not p_mask.any()


def test_select_k_genes():
    k_mask = selection.select_k_genes(3, (4, 8), rng=2)
    assert k_mask.shape == (4, 8)
    print(k_mask)
    assert np.all(k_mask.sum(axis=-1) == 3)
    assert np.all(selection.select_k_genes(40, (4, 10), rng=650))


def test_unselected_genos():
    p_mask = selection.p_select_genes(0.0, (5, 10), rng=1)
    unselected = selection.unselected_genos(p_mask, min_k=2)
    assert np.all(unselected)


def test_select_min_k_genes():
    p_mask = selection.p_select_genes(0.0, (5, 10), rng=1)
    enforced = selection.select_min_k_genes(p_mask, min_k=2, rng=3)
    assert np.all(enforced.sum(axis=-1) >= 2)


def test_gaussian_mut_pipeline_keeps_valid_range():
    pop = np.linspace(0.05, 0.95, 24).reshape(6, 4)
    mutated = gaussian_mut_pipeline(pop, p=0.5, sigma=0.4, min_k=1, rng=101)
    assert mutated.shape == pop.shape
    assert np.all((mutated >= 0.0) & (mutated < 1.0))
    unnormalized = gaussian_mut_pipeline(
        pop, p=1.0, sigma=5.0, normalizer=lambda x: np.asarray(x), rng=101
    )
    assert not np.all((unnormalized >= 0.0) & (unnormalized < 1.0))


class TestCrossoverPipeline:
    def test_symmetric_flattening(self):
        # Two populations of 3 individuals with 4 genes each
        pop_1 = np.zeros((3, 4))
        pop_2 = np.ones((3, 4)) - 1e-16
        single = crossover_pipeline(
            pop_1,
            pop_2,
            p=0.5,
            min_k=1,
            symmetric=False,
            rng=5,
        )
        assert single.shape == (3, 4)
        sym_none = crossover_pipeline(
            pop_1,
            pop_2,
            p=0.5,
            min_k=1,
            symmetric=True,
            flatten=FlattenOp.NONE,
            rng=5
        )
        assert sym_none.shape == (3, 2, 4)
        sym_group = crossover_pipeline(
            pop_1,
            pop_2,
            p=0.5,
            min_k=1,
            symmetric=True,
            flatten=FlattenOp.GROUP,
            rng=5
        )
        assert sym_group.shape == (6, 4)
        sym_interleave = crossover_pipeline(
            pop_1,
            pop_2,
            p=0.5,
            min_k=1,
            symmetric=True,
            flatten=FlattenOp.INTERLEAVE,
            rng=5
        )
        assert sym_interleave.shape == (6, 4)

    def test_accepts_str(self):
        pop_1 = np.zeros((3, 4))
        pop_2 = np.ones((3, 4)) - 1e-16
        crossover_pipeline(pop_1, pop_2, flatten="group")
