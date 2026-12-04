"""Stable separable least squares and Poisson projection.

No normal equations are formed for the least-squares solve. The derivative
includes the residual-dependent Golub--Pereyra term on a fixed NNLS active set.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls, minimize


@dataclass
class Projection:
    coefficients: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray
    active: np.ndarray
    rank: int
    condition: float
    singular_values: np.ndarray
    design: np.ndarray
    sigma: np.ndarray
    success: bool = True
    objective: float = 0.0


def _inputs(design, y, sigma=None):
    a, y = np.asarray(design, float), np.asarray(y, float)
    if a.ndim != 2 or y.ndim != 1 or a.shape[0] != len(y):
        raise ValueError("design must be n by p, y must be n")
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, float)
    if s.shape != y.shape or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("sigma must be finite and strictly positive")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(y)):
        raise ValueError("nonfinite linear problem")
    return a, y, s


def project_nonnegative(design, y, sigma=None):
    """Minimize ||(A c-y)/sigma||² subject to c>=0, using scaled NNLS."""
    a, y, sigma = _inputs(design, y, sigma)
    aw, yw = a / sigma[:, None], y / sigma
    norm = np.linalg.norm(aw, axis=0)
    good = norm > np.finfo(float).tiny
    b = aw[:, good] / norm[good]
    beta = np.zeros(a.shape[1])
    if b.shape[1]:
        beta[good] = nnls(b, yw, maxiter=max(100, 10 * b.shape[1]))[0]
    c = np.divide(beta, norm, out=np.zeros_like(beta), where=good)
    active = good & (beta > max(1.0, np.max(beta, initial=0)) * 1e-10)
    sv = np.linalg.svd(aw[:, active] / norm[active], compute_uv=False) if np.any(active) else np.array([])
    rank = int(np.sum(sv > (sv[0] * max(aw.shape) * np.finfo(float).eps))) if len(sv) else 0
    condition = float(sv[0] / sv[-1]) if len(sv) and rank == len(sv) else float("inf")
    fit = a @ c
    residual = (fit - y) / sigma
    return Projection(c, fit, residual, active, rank, condition, sv, a, sigma,
                      objective=float(residual @ residual / 2))


def projected_jacobian(projection, design_derivatives):
    """Exact reduced-residual derivative for a locally constant NNLS active set.

    design_derivatives is an iterable of dA/dx_j, each with the shape of A.
    Rank-changing/active-set-changing points are nonsmooth; caller may use a
    finite-difference residual Jacobian there. Linear column scaling is held
    fixed locally, which is a harmless reparameterization of nuisance variables.
    """
    p = projection
    a = p.design / p.sigma[:, None]
    mask = p.active
    if np.any(mask):
        norm = np.linalg.norm(a[:, mask], axis=0)
        u, s, vt = np.linalg.svd(a[:, mask] / norm, full_matrices=False)
        keep = s > s[0] * max(a.shape) * np.finfo(float).eps
        u, s, vt = u[:, keep], s[keep], vt[keep]
    cols = []
    for da in design_derivatives:
        da = np.asarray(da, float) / p.sigma[:, None]
        v = da @ p.coefficients
        if np.any(mask):
            v = v - u @ (u.T @ v)
            rhs = (da[:, mask] / norm).T @ p.residual
            v = v - u @ ((vt @ rhs) / s)
        cols.append(v)
    return np.column_stack(cols) if cols else np.empty((a.shape[0], 0))


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if np.any(y < 0) or np.any(mu <= 0):
        raise ValueError("Poisson data must be nonnegative and means positive")
    term = mu - y
    positive = y > 0
    term[positive] += y[positive] * np.log(y[positive] / mu[positive])
    return float(2 * np.sum(term))


def project_poisson(design, y, initial=None, maxiter=400):
    """Convex nonnegative Poisson likelihood fit of linear coefficients.

    Excludes factorial constants. For counts only: pre-subtracted background or
    negative intensities must use their actual measurement-error model instead.
    """
    a, y, _ = _inputs(design, y)
    if np.any(a < 0) or np.any(y < 0):
        raise ValueError("Poisson projection requires nonnegative counts and design")
    impossible = (np.max(a, axis=1, initial=0.0) == 0) & (y > 0)
    if np.any(impossible):
        raise ValueError("Poisson model has zero support for positive observed counts.")
    norm = np.max(a, axis=0)
    norm[norm == 0] = 1.0
    b = a / norm
    # Normalize observations and coefficients together to improve conditioning.
    count_scale = max(1.0, float(np.mean(y)))
    yn = y / count_scale
    if initial is None:
        beta0 = project_nonnegative(b, yn, np.sqrt(np.maximum(yn, 1 / count_scale))).coefficients
    else:
        beta0 = np.asarray(initial) * norm / count_scale
    def fg(beta):
        mu = np.maximum(b @ beta, 1e-12)
        f = np.sum(mu - yn * np.log(mu))
        g = b.T @ (1 - yn / mu)
        return float(f), g
    opt = minimize(fg, np.maximum(beta0, 1e-9), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * len(beta0),
                   options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8, "maxls": 40})
    c = opt.x * count_scale / norm
    mu = np.maximum(a @ c, 1e-12)
    active = opt.x > max(1., np.max(opt.x, initial=0)) * 1e-10
    bw = a[:, active] / np.sqrt(mu)[:, None]
    sv = np.linalg.svd(bw / np.maximum(np.linalg.norm(bw, axis=0), 1e-300), compute_uv=False) if np.any(active) else np.array([])
    rank = int(np.sum(sv > sv[0] * max(a.shape) * np.finfo(float).eps)) if len(sv) else 0
    cond = float(sv[0] / sv[-1]) if len(sv) and rank == len(sv) else float("inf")
    return Projection(c, mu, (mu-y)/np.sqrt(mu), active, rank, cond, sv, a,
                      np.sqrt(mu), bool(opt.success), poisson_deviance(y, mu)/2)
