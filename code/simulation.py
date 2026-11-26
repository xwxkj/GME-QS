"""Synthetic vector-domain model and numerical linear algebra."""

import numpy as np
import time
from dataclasses import dataclass

# ----------------------------- Basic linear algebra -----------------------------


def orth(A, tol=1e-9):
    """Rank-revealing orthonormal basis, including dependent columns."""
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError("A must be a matrix")
    if A.shape[1] == 0:
        return np.empty((A.shape[0], 0), dtype=complex)
    U, singular_values, _ = np.linalg.svd(A, full_matrices=False)
    if singular_values[0] == 0:
        return U[:, :0]
    return U[:, singular_values > tol * max(A.shape) * singular_values[0]]


def proj_energy(Q, X):
    if Q.shape[1] == 0:
        return np.zeros(X.shape[1])
    Y = Q.conj().T @ X
    return np.sum(np.abs(Y) ** 2, axis=0)


def invsqrtm(S, eps=1e-3):
    Sh = (S + S.conj().T) / 2
    d, U = np.linalg.eigh(Sh)
    floor = eps * max(float(np.mean(np.maximum(d, 0))), 1e-12)
    d = np.maximum(d, floor)
    return U @ np.diag(1 / np.sqrt(d)) @ U.conj().T


def make_cov(N, rho=0.4):
    idx = np.arange(N)
    return (rho ** np.abs(idx[:, None] - idx[None, :])).astype(complex)


def complex_normal_cov(R, n_samples, rng):
    N = R.shape[0]
    L = np.linalg.cholesky(R + 1e-12 * np.eye(N))
    W = (
        rng.standard_normal((N, n_samples)) + 1j * rng.standard_normal((N, n_samples))
    ) / np.sqrt(2)
    return L @ W


# ----------------------------- Signal model -----------------------------


def steering_vec(params, Nr=10, Nd=8, phase=None):
    # Range-Doppler virtual steering vector. params=(range-like normalized frequency, Doppler-like normalized frequency)
    r, f = float(params[0]), float(params[1])
    nr = np.arange(Nr)
    nd = np.arange(Nd)
    ar = np.exp(1j * 2 * np.pi * nr * r) / np.sqrt(Nr)
    ad = np.exp(1j * 2 * np.pi * nd * f) / np.sqrt(Nd)
    v = np.kron(ad, ar)
    if phase is not None:
        v = v * phase
    return v


def B_from_params(params, Nr=10, Nd=8, phase=None):
    params = np.asarray(params).reshape(-1, 2)
    return np.column_stack([steering_vec(p, Nr, Nd, phase=phase) for p in params])


def true_params_from(J, delta):
    target = np.array([0.435, 0.540])
    first = np.array([target[0] - delta, target[1] - 0.18 * delta])
    pool = [
        first,
        np.array([0.665, 0.215]),
        np.array([0.218, 0.745]),
        np.array([0.812, 0.468]),
    ]
    if not 1 <= J <= len(pool):
        raise ValueError("True order must be between 1 and 4")
    return np.clip(np.vstack(pool[:J]), 0.02, 0.98)


@dataclass
class Scenario:
    R: np.ndarray
    Sinv: np.ndarray
    target: np.ndarray
    truep: np.ndarray
    A: np.ndarray
    B_true: np.ndarray
    Aw: np.ndarray
    Bw_true: np.ndarray
    XLw: np.ndarray
    Nr: int
    Nd: int
    K: int
    L: int
    phase: np.ndarray
    mismatch_sigma: float
    whitening_metadata: dict | None = None


def make_scenario(
    seed=100,
    Nr=10,
    Nd=8,
    K=120,
    L=6,
    J_true=2,
    delta=0.030,
    mismatch_sigma=0.0,
    rho=0.4,
    JNR_learn_dB=18,
    physical_seed=None,
    training_seed=None,
    learning_seed=None,
):
    rng = np.random.default_rng(seed)
    physical_rng = rng if physical_seed is None else np.random.default_rng(physical_seed)
    training_rng = rng if training_seed is None else np.random.default_rng(training_seed)
    learning_rng = rng if learning_seed is None else np.random.default_rng(learning_seed)
    N = Nr * Nd
    R = make_cov(N, rho)
    Z = complex_normal_cov(R, K, training_rng)
    S = (Z @ Z.conj().T) / K
    Sinv = invsqrtm(S, eps=1e-3)
    covariance_eigenvalues = np.linalg.eigvalsh((S + S.conj().T) / 2)
    eigenvalue_floor = 1e-3 * max(
        float(np.mean(np.maximum(covariance_eigenvalues, 0))), 1e-12
    )
    target = np.array([0.435, 0.540])
    truep = true_params_from(J_true, delta)
    # Unknown jammer manifold phase perturbation. Target steering is assumed known/nominal.
    phase = (
        np.exp(1j * mismatch_sigma * physical_rng.standard_normal(N))
        if mismatch_sigma > 0
        else np.ones(N, dtype=complex)
    )
    A = steering_vec(target, Nr, Nd, phase=None)[:, None]
    B_true = B_from_params(truep, Nr, Nd, phase=phase)
    JNR = 10 ** (JNR_learn_dB / 10)
    beta = (
        (learning_rng.standard_normal((J_true, L)) + 1j * learning_rng.standard_normal((J_true, L)))
        / np.sqrt(2)
        * np.sqrt(JNR)
    )
    XL = B_true @ beta + complex_normal_cov(R, L, learning_rng)
    return Scenario(
        R=R,
        Sinv=Sinv,
        target=target,
        truep=truep,
        A=A,
        B_true=B_true,
        Aw=Sinv @ A,
        Bw_true=Sinv @ B_true,
        XLw=Sinv @ XL,
        Nr=Nr,
        Nd=Nd,
        K=K,
        L=L,
        phase=phase,
        mismatch_sigma=mismatch_sigma,
        whitening_metadata={
            "covariance_convention": "sample_covariance_scatter_divided_by_K",
            "eigenvalue_floor": eigenvalue_floor,
            "floored_eigenvalues": int(np.sum(covariance_eigenvalues < eigenvalue_floor)),
            "dimension": N,
            "secondary_snapshots": K,
        },
    )


def canonical_sin2(Aw, Bw):
    Qa, Qb = orth(Aw), orth(Bw)
    if Qa.shape[1] == 0 or Qb.shape[1] == 0:
        return 1.0
    s = np.linalg.svd(Qa.conj().T @ Qb, compute_uv=False)
    return float(max(0.0, 1 - float(s.max()) ** 2))


# ----------------------------- Nuisance subspace learning -----------------------------


def build_Bw(params, Sinv, Nr=10, Nd=8):
    return Sinv @ B_from_params(np.asarray(params).reshape(-1, 2), Nr, Nd, phase=None)


def fit_objective(params_flat, XLw, Sinv, Nr=10, Nd=8):
    params = np.asarray(params_flat).reshape(-1, 2)
    if np.any(params < 0) or np.any(params > 1):
        return 1e6
    Bw = build_Bw(params, Sinv, Nr, Nd)
    Qb = orth(Bw)
    total = np.linalg.norm(XLw, "fro") ** 2 + 1e-12
    captured = np.sum(np.abs(Qb.conj().T @ XLw) ** 2) if Qb.shape[1] else 0.0
    return float(np.clip((total - captured) / total, 0.0, 1.0))


def grid_greedy(XLw, Sinv, Nr=10, Nd=8, J=2, grid_n=11):
    vals = np.linspace(0.02, 0.98, grid_n)
    cand = np.array([(r, f) for r in vals for f in vals])
    residual = XLw.copy()
    chosen = []
    for _ in range(J):
        scores = []
        for p in cand:
            q = orth(build_Bw([p], Sinv, Nr, Nd))
            scores.append(np.sum(np.abs(q.conj().T @ residual) ** 2))
        best = cand[int(np.argmax(scores))]
        chosen.append(best)
        Q = orth(build_Bw(chosen, Sinv, Nr, Nd))
        residual = XLw - Q @ (Q.conj().T @ XLw)
    return np.asarray(chosen)


def pso_simple(XLw, Sinv, seed_params, Nr=10, Nd=8, n_particles=12, n_iter=10, seed=0):
    rng = np.random.default_rng(seed)
    J = np.asarray(seed_params).reshape(-1, 2).shape[0]
    dim = 2 * J
    X = rng.random((n_particles, dim))
    X[0] = np.asarray(seed_params).ravel()
    V = 0.08 * rng.standard_normal((n_particles, dim))
    vals = np.array([fit_objective(x, XLw, Sinv, Nr, Nd) for x in X])
    P, Pvals = X.copy(), vals.copy()
    G = X[np.argmin(vals)].copy()
    Gval = vals.min()
    for _ in range(n_iter):
        rp, rg = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        V = 0.72 * V + 1.35 * rp * (P - X) + 1.35 * rg * (G - X)
        X = np.clip(X + V, 0, 1)
        vals = np.array([fit_objective(x, XLw, Sinv, Nr, Nd) for x in X])
        better = vals < Pvals
        P[better], Pvals[better] = X[better], vals[better]
        if vals.min() < Gval:
            G = X[np.argmin(vals)].copy()
            Gval = vals.min()
    return G.reshape(J, 2)


def local_profile_candidates(x, score_func, profile_n=11, keep_per_dir=1):
    dim = len(x)
    cands = [x.copy()]
    dirs = []
    for m in range(dim):
        d = np.zeros(dim)
        d[m] = 1
        dirs.append(d)
    rng = np.random.default_rng(9123 + dim)
    for _ in range(2):
        d = rng.standard_normal(dim)
        d /= np.linalg.norm(d)
        dirs.append(d)
    for d in dirs:
        tlo, thi = -np.inf, np.inf
        for m in range(dim):
            if abs(d[m]) < 1e-12:
                continue
            lo, hi = (0 - x[m]) / d[m], (1 - x[m]) / d[m]
            if lo > hi:
                lo, hi = hi, lo
            tlo, thi = max(tlo, lo), min(thi, hi)
        if not np.isfinite(tlo) or not np.isfinite(thi) or thi <= tlo:
            continue
        ts = np.linspace(tlo, thi, profile_n)
        xs = [np.clip(x + t * d, 0, 1) for t in ts]
        vs = np.array([score_func(xx) for xx in xs])
        inds = []
        for i in range(len(vs)):
            left = vs[i - 1] if i > 0 else np.inf
            right = vs[i + 1] if i < len(vs) - 1 else np.inf
            if vs[i] <= left and vs[i] <= right:
                inds.append(i)
        for i in sorted(inds, key=lambda k: vs[k])[:keep_per_dir]:
            lo = ts[max(0, i - 1)]
            hi = ts[min(len(ts) - 1, i + 1)]
            ts2 = np.linspace(lo, hi, 7)
            xs2 = [np.clip(x + t * d, 0, 1) for t in ts2]
            vs2 = np.array([score_func(xx) for xx in xs2])
            cands.append(xs2[int(np.argmin(vs2))])
    return cands


def me_qpg_search(
    sc: Scenario, tau=0.20, P=6, G=2, seed=0, *, assumed_order=None,
    trace=None,
):
    """Population search with a finite target-separation penalty."""
    rng = np.random.default_rng(seed)
    J = sc.truep.shape[0] if assumed_order is None else assumed_order
    if isinstance(J, (bool, np.bool_)) or not isinstance(J, (int, np.integer)) or J < 1:
        raise ValueError("assumed_order must be a positive integer")
    dim = 2 * J
    grid = grid_greedy(sc.XLw, sc.Sinv, sc.Nr, sc.Nd, J=J, grid_n=11)

    def sin2(x):
        return canonical_sin2(
            sc.Aw, build_Bw(np.asarray(x).reshape(J, 2), sc.Sinv, sc.Nr, sc.Nd)
        )

    def raw_score(x):
        f = fit_objective(x, sc.XLw, sc.Sinv, sc.Nr, sc.Nd)
        s2 = sin2(x)
        return f + (0 if s2 >= tau else 2.0 + 20.0 * (tau - s2) ** 2)

    objective_evaluations = 0

    def score(x):
        nonlocal objective_evaluations
        objective_evaluations += 1
        return raw_score(x)

    trace_seconds = 0.0

    def record(stage, population, population_values):
        nonlocal trace_seconds
        if trace is None:
            return
        start = time.perf_counter()
        candidates = []
        for x, value in zip(population, population_values):
            basis = orth(build_Bw(np.asarray(x).reshape(J, 2), sc.Sinv, sc.Nr, sc.Nd))
            candidates.append({
                "parameters": np.asarray(x).reshape(J, 2).tolist(),
                "protected_objective": float(value),
                "quotient_score": float(sin2(x)),
                "basis_rank": int(basis.shape[1]),
            })
        trace["populations"].append({"stage": stage, "candidates": candidates})
        trace_seconds += time.perf_counter() - start

    if trace is not None:
        trace.clear()
        trace.update({
            "assumed_order": int(J),
            "population_limit": int(P),
            "generations": int(G),
            "directional_profile_points": 11,
            "local_refinement_points": 7,
            "separation_rule": "flattened_parameter_distance_exceeds_0.001",
            "populations": [],
        })

    pop = [grid.ravel()]
    # add around grid and random diverse parents
    for _ in range(max(P * 2, 12)):
        if rng.random() < 0.65:
            x = np.clip(grid.ravel() + 0.10 * rng.standard_normal(dim), 0, 1)
        else:
            x = rng.random(dim)
        pop.append(x)
    vals = np.array([score(x) for x in pop])
    record("initial_candidates", pop, vals)
    keep = np.argsort(vals)[:P]
    pop = [pop[i] for i in keep]
    record("retained_initial_population", pop, vals[keep])
    for generation in range(G):
        cands = []
        for x in pop:
            cands.extend(
                local_profile_candidates(x, score, profile_n=11, keep_per_dir=1)
            )
        vals = np.array([score(x) for x in cands])
        order = np.argsort(vals)
        new, new_values = [], []
        for i in order:
            if all(np.linalg.norm(cands[i] - y) > 1e-3 for y in new):
                new.append(cands[i])
                new_values.append(vals[i])
            if len(new) >= P:
                break
        pop = new
        record(f"generation_{generation + 1}", pop, new_values)
    vals = np.array([score(x) for x in pop])
    best = pop[int(np.argmin(vals))]
    if trace is not None:
        trace["objective_evaluations"] = objective_evaluations
        trace["trace_seconds"] = trace_seconds
        trace["returned_best_parameters"] = best.reshape(J, 2).tolist()
        trace["returned_best_objective"] = float(vals.min())
        trace["coarse_parameters"] = grid.tolist()
    return best.reshape(J, 2), grid


def residual_augmented_B(
    sc: Scenario, Bparam, tau_res=0.15, max_extra=2, energy_ratio_thresh=0.46
):
    """Augment the nuisance basis subject to energy and angle tests."""
    Qb = orth(Bparam)
    Rres = sc.XLw - Qb @ (Qb.conj().T @ sc.XLw) if Qb.shape[1] else sc.XLw.copy()
    U, s, _ = np.linalg.svd(Rres, full_matrices=False)
    if s.size == 0:
        return Bparam, 0
    total = np.sum(s**2) + 1e-12
    extras = []
    for i in range(min(max_extra, len(s))):
        if s[i] ** 2 / total < energy_ratio_thresh:
            continue
        ui = U[:, [i]]
        if canonical_sin2(sc.Aw, ui) >= tau_res:
            extras.append(ui)
    if not extras:
        return Bparam, 0
    Baug = np.column_stack([Bparam] + extras)
    # Final target-protection guard: if augmentation kills target quotient too much, keep parametric only.
    if canonical_sin2(sc.Aw, Baug) < 0.10:
        return Bparam, 0
    return Baug, len(extras)


