import numpy as np
from porousxrd.linalg import project_nonnegative, projected_jacobian, project_poisson


def test_full_projected_jacobian_with_nonzero_residual():
    x = np.linspace(-1, 1, 300)
    def design(t):
        return np.column_stack([np.exp(-((x-t)/.3)**2), np.ones(len(x)), (x+1)/2])
    y = design(.12) @ [3, 1, .4] + .07*np.sin(12*x)
    t = .05
    p = project_nonnegative(design(t), y)
    h = 1e-6
    da = (design(t+h)-design(t-h))/(2*h)
    exact = projected_jacobian(p, [da])[:, 0]
    numeric = (project_nonnegative(design(t+h),y).residual-project_nonnegative(design(t-h),y).residual)/(2*h)
    assert np.max(np.abs(exact-numeric)) < 1e-6


def test_projection_scale_invariance_and_inactive_column():
    rng = np.random.default_rng(12)
    a = rng.random((100, 4))
    y = a @ [2, 0, 3, 1]
    p = project_nonnegative(a * np.array([1e9, 1e-8, 1e3, 2]), y)
    assert np.allclose(p.fitted, y, atol=1e-10)
    assert not p.active[1]


def test_poisson_linear_intensity_mean():
    y = np.array([0, 1, 4, 0, 12, 2], float)
    p = project_poisson(np.ones((len(y), 1)), y)
    assert np.allclose(p.coefficients, np.mean(y), rtol=1e-6)
    assert p.success
