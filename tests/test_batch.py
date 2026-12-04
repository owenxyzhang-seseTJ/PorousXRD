"""Scientific score equivalence, invariant guards and bounded batch searching."""
from copy import deepcopy
import numpy as np
import pytest

from porousxrd.crystal import Cell, Atom, Crystal, Instrument, PowderData
from porousxrd.diffraction import reflection_intensities
from porousxrd.search import (FragmentModel, RigidFragment, Torsion, PowderObjective,
                             search_candidates, solve_structure)
from porousxrd.batch import (FixedCellScorer, expanded_coordinates,
                            fragment_coordinates_batch, rank_fixed_candidates)


def problem(noise=True):
    model = FragmentModel(Cell(7.1, 8.3, 9.7, 82., 93., 105.),
                          [RigidFragment(['C', 'O', 'N'], [[0, 0, 0], [1.2, .2, 0], [.1, 1.3, .2]])],
                          fixed_atoms=[Atom('Zn', [0, 0, 0])])
    truth = np.array([.17, .28, .34, .24, -.38, .13])
    inst = Instrument(w=.0225, eta=.35)
    x = np.linspace(5., 35., 360)
    empty = PowderData(x, np.ones(len(x)), np.ones(len(x)))
    initial = PowderObjective(empty, model, inst, background_degree=2)
    y = .002*(initial.profile @ reflection_intensities(model.decode(truth), initial.reflections))
    y += initial.background @ np.array([12., 3., .7])
    if noise:
        y += np.random.default_rng(1729).normal(0, .6, len(x))
    data = PowderData(x, y, np.full(len(x), .6))
    return model, truth, inst, data


@pytest.mark.parametrize('projection', ['profile', 'gram', 'auto'])
@pytest.mark.parametrize('bin_size', [1, 3])
def test_fixed_scores_match_original_full_residual(projection, bin_size):
    model, truth, inst, data = problem()
    rng = np.random.default_rng(29)
    parameters = np.vstack([truth, truth+rng.normal(0, .03, (12, 6))])
    crystals = [model.decode(p) for p in parameters]
    scorer = FixedCellScorer(data, crystals[0], inst, backend='numpy',
                            projection=projection, background_degree=2, bin_size=bin_size,
                            batch_size=4)
    reference = PowderObjective(data, model, inst, background_degree=2,
                                bin_size=bin_size, reflections=scorer.reflections)
    expected = np.array([reference(p) for p in parameters])
    actual = scorer.score_crystals(crystals)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-8)
    assert np.argmin(actual) == np.argmin(expected)
    np.testing.assert_array_equal(np.argsort(actual), np.argsort(expected))


def test_gram_perfect_fit_uses_stable_residual_fallback():
    model, truth, inst, data = problem(noise=False)
    crystal = model.decode(truth)
    scorer = FixedCellScorer(data, crystal, inst, backend='numpy', projection='gram',
                            background_degree=2)
    actual = scorer.score_crystals([crystal])
    assert actual[0] < 1e-14
    assert scorer.diagnostics['gram_stable_residual_fallbacks'] == 1


def test_score_plan_rejects_mutated_physical_invariants():
    model, truth, inst, data = problem()
    crystal = model.decode(truth)
    scorer = FixedCellScorer(data, crystal, inst, backend='numpy')
    for change in ('cell', 'occupancy', 'uiso', 'elements'):
        changed = deepcopy(crystal)
        if change == 'cell': changed.cell.a += .01
        if change == 'occupancy': changed.atoms[0].occupancy = .7
        if change == 'uiso': changed.atoms[0].u_iso += .01
        if change == 'elements': changed.atoms[0].element = 'Cu'
        with pytest.raises(ValueError, match='differs'):
            scorer.score_crystals([changed])
    assert scorer.score_positions(np.empty((0, len(crystal.atoms), 3))).shape == (0,)


def test_special_position_multiplicity_cannot_reuse_wrong_plan():
    _, _, inst, data = problem()
    crystal = Crystal(Cell(8, 9, 10), [Atom('C', [0, 0, 0]), Atom('O', [.13, .24, .35])], 'P -1')
    scorer = FixedCellScorer(data, crystal, inst, backend='numpy')
    moved = deepcopy(crystal)
    moved.atoms[0].frac = np.array([.1, .2, .3])
    with pytest.raises(ValueError, match='orbit multiplicity'):
        scorer.score_crystals([moved])


@pytest.mark.parametrize('changed', ['cell', 'spacegroup', 'instrument'])
def test_reusing_objective_rejects_different_prepared_physics(changed):
    model, truth, inst, data = problem()
    objective = PowderObjective(data, model, inst)
    crystal = model.decode(truth)
    if changed == 'cell': crystal.cell.a += .1
    if changed == 'spacegroup': crystal.spacegroup = 'P -1'
    if changed == 'instrument': inst.zero += .1
    with pytest.raises(ValueError, match='differs|changed after preparation'):
        FixedCellScorer.from_objective(objective, crystal, backend='numpy')


def test_explicit_gram_budget_includes_preparation_temporaries():
    model, truth, inst, data = problem()
    model.cell = Cell(20., 20., 20.)
    objective = PowderObjective(data, model, inst)
    with pytest.raises(ValueError, match='Gram preparation exceeds workspace'):
        FixedCellScorer.from_objective(objective, model.decode(truth), backend='numpy',
                                      projection='gram', max_workspace_mb=1)


def test_vectorized_fragment_decoder_preserves_torsions_and_origin_fixing():
    fragment = RigidFragment(['C']*4, [[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [3, 1.5, 0]],
                             torsions=[Torsion((0, 1), (2, 3))])
    other = RigidFragment(['O'], [[0, 0, 0]], orientable=False)
    model = FragmentModel(Cell(10, 11, 12, 78, 93, 105), [fragment, other], fix_first_origin=True)
    bounds = np.asarray(model.bounds)
    p = np.random.default_rng(19).uniform(bounds[:, 0], bounds[:, 1], (7, len(bounds)))
    expected = np.asarray([expanded_coordinates(model.decode(row))[0] for row in p])
    np.testing.assert_allclose(fragment_coordinates_batch(model, p), expected, rtol=0, atol=4e-16)
    assert fragment_coordinates_batch(model, np.empty((0, len(bounds)))).shape == (0, 5, 3)


def test_population_scoring_matches_scalar_with_geometry_penalty():
    from porousxrd.restraints import GeometryRestraints
    model, truth, inst, data = problem()
    restraints = GeometryRestraints(contact_minimum=2., contact_sigma=.2)
    p = truth + np.random.default_rng(31).normal(0, .02, (9, 6))
    objective = PowderObjective(data, model, inst, background_degree=2, restraints=restraints)
    expected = np.array([objective(row) for row in p])
    objective.configure_batch('numpy', batch_size=3)
    np.testing.assert_allclose(objective.evaluate_batch(p), expected, rtol=2e-10, atol=2e-8)
    np.testing.assert_allclose(objective(p[0]), expected[0], rtol=2e-10, atol=2e-8)
    model.fragments[0].occupancy = .8
    with pytest.raises(ValueError, match='physics changed'):
        objective.evaluate_batch(p)


def test_mutating_cell_or_instrument_before_first_batch_is_rejected():
    model, truth, inst, data = problem()
    objective = PowderObjective(data, model, inst).configure_batch('numpy')
    inst.zero += .01
    with pytest.raises(ValueError, match='instrument changed'):
        objective.evaluate_batch(truth[None, :])


def test_heterogeneous_cif_pool_groups_exact_invariants_and_keeps_all_scores():
    model, truth, inst, data = problem()
    crystals = [model.decode(truth+.03), model.decode(truth), model.decode(truth+.08)]
    crystals[2].cell.a += .2
    ranked, metadata = rank_fixed_candidates(data, crystals, inst, keep=2, backend='numpy',
                                           background_degree=2, projection='profile')
    assert metadata['n_groups'] == 2
    assert metadata['n_scored'] == 3
    assert ranked[0]['index'] == 1
    assert len(metadata['all_scores']) == 3
    assert metadata['all_candidates_scored']
    assert not metadata['unique_structure_proven']


def test_batched_search_budget_and_archive_are_exactly_bounded():
    class Objective:
        def __init__(self): self.actual = 0
        def __call__(self, x):
            self.actual += 1
            return float(x@x)
        def evaluate_batch(self, x):
            self.actual += len(x)
            return np.sum(x*x, axis=1)
    objective = Objective()
    result = search_candidates(objective, [(-1, 1), (-1, 1)], seed=4,
                               n_initial=16, maxiter=10, max_evaluations=29,
                               batch_mode=True, polish=False,
                               initial_candidates=[[.1, .2], [.1, .2]])
    assert result[0].metadata['evaluations']['full'] == 29
    assert objective.actual == 29
    assert result[0].metadata['budget_exhausted']
    assert result[0].metadata['de_updating'] == 'deferred'


def test_batch_search_final_scores_are_rescored_by_reference():
    model, truth, inst, data = problem()
    results = solve_structure(data, model, inst, background_degree=2, coarse_bin=2,
                              n_initial=8, maxiter=1, max_evaluations=25, keep=2,
                              batch_engine='numpy', batch_size=4, seed=5)
    reference = PowderObjective(data, model, inst, background_degree=2)
    assert results
    for result in results:
        assert result.metadata['final_score_recomputed_by_scalar_reference']
        assert result.metadata['batch_mode']
        assert result.metadata['final_reference_rescore_evaluations'] == len(results)
        assert result.metadata['total_full_evaluations'] == result.metadata['evaluations']['full'] + len(results)
        np.testing.assert_allclose(result.score, reference(result.parameters), rtol=1e-12)
