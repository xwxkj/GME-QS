"""
Synthetic common-domain simulation core for GME-QS.
Synthetic benchmark for adaptive detection against structured mainlobe deceptive jamming.

Outputs:
- CSV tables for sweeps over JNR, K, fake-target number, subspace overlap, and steering mismatch.
- Summary CSV and plots.

This is a compact research prototype. Monte Carlo counts are moderate for speed; increase
M_CAL/M_EVAL for paper-grade figures.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass

# ----------------------------- Basic linear algebra -----------------------------


def orth(A, tol=1e-9):
    if A is None:
        return np.zeros((0, 0), dtype=complex)
    A = np.asarray(A)
    if A.size == 0:
        return np.zeros((A.shape[0] if A.ndim else 0, 0), dtype=complex)
    Q, R = np.linalg.qr(A)
    if R.size == 0:
        return np.zeros((A.shape[0], 0), dtype=complex)
    diag = np.abs(np.diag(R))
    if diag.size == 0 or diag.max() <= 0:
        return np.zeros((A.shape[0], 0), dtype=complex)
    rank = int(np.sum(diag > tol * max(A.shape) * diag.max()))
    return Q[:, :rank]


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
):
    rng = np.random.default_rng(seed)
    N = Nr * Nd
    R = make_cov(N, rho)
    Z = complex_normal_cov(R, K, rng)
    S = (Z @ Z.conj().T) / K
    Sinv = invsqrtm(S, eps=1e-3)
    target = np.array([0.435, 0.540])
    truep = true_params_from(J_true, delta)
    # Unknown jammer manifold phase perturbation. Target steering is assumed known/nominal.
    phase = (
        np.exp(1j * mismatch_sigma * rng.standard_normal(N))
        if mismatch_sigma > 0
        else np.ones(N, dtype=complex)
    )
    A = steering_vec(target, Nr, Nd, phase=None)[:, None]
    B_true = B_from_params(truep, Nr, Nd, phase=phase)
    JNR = 10 ** (JNR_learn_dB / 10)
    beta = (
        (rng.standard_normal((J_true, L)) + 1j * rng.standard_normal((J_true, L)))
        / np.sqrt(2)
        * np.sqrt(JNR)
    )
    XL = B_true @ beta + complex_normal_cov(R, L, rng)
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
    )


def cuts(sc: Scenario, M, H1=False, SNR_dB=18, JNR_dB=18, seed=0):
    rng = np.random.default_rng(seed)
    J = sc.truep.shape[0]
    X = complex_normal_cov(sc.R, M, rng)
    JNR = 10 ** (JNR_dB / 10)
    beta = (
        (rng.standard_normal((J, M)) + 1j * rng.standard_normal((J, M)))
        / np.sqrt(2)
        * np.sqrt(JNR)
    )
    X = X + sc.B_true @ beta
    if H1:
        SNR = 10 ** (SNR_dB / 10)
        alpha = (
            (rng.standard_normal((1, M)) + 1j * rng.standard_normal((1, M)))
            / np.sqrt(2)
            * np.sqrt(SNR)
        )
        X = X + sc.A @ alpha
    return X


# ----------------------------- Detection statistics -----------------------------


def qs_stats(Xw, Aw, Bw=None, kind="kelly", mix=0.04):
    N = Xw.shape[0]
    if Bw is None or Bw.size == 0:
        Qb = np.zeros((N, 0), dtype=complex)
        Qc = orth(Aw)
    else:
        Qb = orth(Bw)
        Qc = orth(np.column_stack([Aw, Bw]))
    e_c = proj_energy(Qc, Xw)
    e_b = proj_energy(Qb, Xw)
    norm2 = np.sum(np.abs(Xw) ** 2, axis=0)
    new_e = np.maximum(e_c - e_b, 0)
    if kind == "qace":
        return new_e / np.maximum(norm2 - e_b, 1e-12)
    if kind == "hybrid":
        return new_e / (
            1
            + mix * np.maximum(norm2 - e_c, 0)
            + (1 - mix) * np.maximum(norm2 - e_b, 1e-12)
        )
    # Kelly-type quotient-subspace GLRT monotone statistic
    return new_e / (1 + np.maximum(norm2 - e_c, 0))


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
    return float((total - captured) / total)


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


def me_qpg_search(sc: Scenario, tau=0.20, P=6, G=2, seed=0):
    # Multi-extremum profile search with hard quotient gate. Produces a parametric nuisance candidate.
    rng = np.random.default_rng(seed)
    J = sc.truep.shape[0]
    dim = 2 * J
    grid = grid_greedy(sc.XLw, sc.Sinv, sc.Nr, sc.Nd, J=J, grid_n=11)

    def sin2(x):
        return canonical_sin2(
            sc.Aw, build_Bw(np.asarray(x).reshape(J, 2), sc.Sinv, sc.Nr, sc.Nd)
        )

    def score(x):
        f = fit_objective(x, sc.XLw, sc.Sinv, sc.Nr, sc.Nd)
        s2 = sin2(x)
        return f + (0 if s2 >= tau else 2.0 + 20.0 * (tau - s2) ** 2)

    pop = [grid.ravel()]
    # add around grid and random diverse parents
    for _ in range(max(P * 2, 12)):
        if rng.random() < 0.65:
            x = np.clip(grid.ravel() + 0.10 * rng.standard_normal(dim), 0, 1)
        else:
            x = rng.random(dim)
        pop.append(x)
    vals = np.array([score(x) for x in pop])
    pop = [pop[i] for i in np.argsort(vals)[:P]]
    for _ in range(G):
        cands = []
        best = pop[0]
        for x in pop:
            cands.extend(
                local_profile_candidates(x, score, profile_n=11, keep_per_dir=1)
            )
            # line between candidate and best
            if np.linalg.norm(best - x) > 1e-6:
                d = (best - x) / np.linalg.norm(best - x)
                cands.extend(
                    local_profile_candidates(x, score, profile_n=9, keep_per_dir=1)[0:1]
                )
        vals = np.array([score(x) for x in cands])
        order = np.argsort(vals)
        new = []
        for i in order:
            if all(np.linalg.norm(cands[i] - y) > 1e-3 for y in new):
                new.append(cands[i])
            if len(new) >= P:
                break
        pop = new
    vals = np.array([score(x) for x in pop])
    best = pop[int(np.argmin(vals))]
    return best.reshape(J, 2), grid


def residual_augmented_B(
    sc: Scenario, Bparam, tau_res=0.15, max_extra=2, energy_ratio_thresh=0.46
):
    # Data-aided residual guard: add structured residual directions from target-free cells only if they are
    # stable, energetic, and sufficiently separated from the target subspace.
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


def learn_methods(sc: Scenario, seed=0):
    J = sc.truep.shape[0]
    Aw = sc.Aw
    grid = grid_greedy(sc.XLw, sc.Sinv, sc.Nr, sc.Nd, J=J, grid_n=11)
    pso = pso_simple(sc.XLw, sc.Sinv, grid, sc.Nr, sc.Nd, seed=seed + 11)
    me, grid2 = me_qpg_search(sc, tau=0.20, P=6, G=2, seed=seed + 37)
    Bgrid = build_Bw(grid, sc.Sinv, sc.Nr, sc.Nd)
    Bpso = build_Bw(pso, sc.Sinv, sc.Nr, sc.Nd)
    Bme = build_Bw(me, sc.Sinv, sc.Nr, sc.Nd)
    Bqpr, extra = residual_augmented_B(
        sc, Bme, tau_res=0.15, max_extra=2, energy_ratio_thresh=0.48
    )
    U, _, _ = np.linalg.svd(sc.XLw, full_matrices=False)
    methods = {
        "Kelly/ASD": lambda Xw: qs_stats(Xw, Aw, None, "kelly"),
        "Grid-QS": lambda Xw, B=Bgrid: qs_stats(Xw, Aw, B, "kelly"),
        "PCA/NSJM-QS": lambda Xw, U=U, J=J: qs_stats(
            Xw, Aw, U[:, : max(1, J)], "kelly"
        ),
        "RJNS-wide-QS": lambda Xw, U=U, J=J: qs_stats(
            Xw, Aw, U[:, : min(U.shape[1], J + 2)], "kelly"
        ),
        "PSO-QS": lambda Xw, B=Bpso: qs_stats(Xw, Aw, B, "kelly"),
        "QPG-ME-QS": lambda Xw, B=Bme: qs_stats(Xw, Aw, B, "kelly"),
        "QPR-ME-QS": lambda Xw, B=Bqpr: qs_stats(Xw, Aw, B, "kelly"),
        "Oracle-QS": lambda Xw: qs_stats(Xw, Aw, sc.Bw_true, "kelly"),
    }
    meta = {
        "grid_params": grid,
        "pso_params": pso,
        "me_params": me,
        "qpg_sin2": canonical_sin2(Aw, Bme),
        "qpr_sin2": canonical_sin2(Aw, Bqpr),
        "qpg_obj": fit_objective(me.ravel(), sc.XLw, sc.Sinv, sc.Nr, sc.Nd),
        "extra_dims": extra,
    }
    return methods, meta


# ----------------------------- Evaluation helpers -----------------------------


def calibrate_robust(
    sc: Scenario, methods, M=500, pfa=0.01, jnr_grid=(10, 18, 26, 30), seed=0
):
    qs_by_method = {name: [] for name in methods}
    for jnr in jnr_grid:
        X0w = sc.Sinv @ cuts(
            sc, M, H1=False, JNR_dB=jnr, seed=seed + 1000 + int(jnr * 7)
        )
        for name, f in methods.items():
            qs_by_method[name].append(np.quantile(f(X0w), 1 - pfa))
    return {name: float(max(vals)) for name, vals in qs_by_method.items()}


def eval_pd_pfa(
    sc: Scenario,
    methods,
    thr,
    SNR_dB=18,
    JNR_eval_dB=18,
    M=800,
    jnr_grid=(10, 18, 26, 30),
    seed=0,
):
    rows_pd, rows_pfa = [], []
    X1w = sc.Sinv @ cuts(
        sc, M, H1=True, SNR_dB=SNR_dB, JNR_dB=JNR_eval_dB, seed=seed + 222
    )
    for n, f in methods.items():
        rows_pd.append({"Method": n, "Pd": float(np.mean(f(X1w) > thr[n]))})
    for jnr in jnr_grid:
        X0w = sc.Sinv @ cuts(
            sc, M, H1=False, JNR_dB=jnr, seed=seed + 333 + int(jnr * 13)
        )
        for n, f in methods.items():
            rows_pfa.append(
                {"Method": n, "JNR_dB": jnr, "Pfa": float(np.mean(f(X0w) > thr[n]))}
            )
    return pd.DataFrame(rows_pd), pd.DataFrame(rows_pfa)


def run_one(
    label, variable, value, sc_kwargs, out_records, Mcal=2300, Meval=3200, seed=0
):
    sc = make_scenario(seed=seed, **sc_kwargs)
    methods, meta = learn_methods(sc, seed=seed)
    thr = calibrate_robust(sc, methods, M=Mcal, pfa=0.01, seed=seed)
    pd_df, pfa_df = eval_pd_pfa(
        sc, methods, thr, SNR_dB=18, JNR_eval_dB=18, M=Meval, seed=seed
    )
    maxpfa = pfa_df.groupby("Method")["Pfa"].max().to_dict()
    for _, r in pd_df.iterrows():
        out_records.append(
            {
                "Sweep": label,
                "Variable": variable,
                "Value": value,
                "Method": r["Method"],
                "Pd_at_18dB": float(r["Pd"]),
                "MaxPfa_JNR10_30": float(maxpfa[r["Method"]]),
                "J_true": sc.truep.shape[0],
                "K": sc.K,
                "L": sc.L,
                "delta": float(sc_kwargs.get("delta", 0.03)),
                "mismatch_sigma": float(sc_kwargs.get("mismatch_sigma", 0.0)),
                "qpg_sin2": meta["qpg_sin2"],
                "qpr_sin2": meta["qpr_sin2"],
                "qpg_obj": meta["qpg_obj"],
                "extra_dims": meta["extra_dims"],
            }
        )
    return sc, meta, pd_df, pfa_df


def main(out=None):
    if out is None:
        out = Path(__file__).resolve().parent
    out = Path(out)
    records = []
    detail_pfa_frames = []
    seed0 = 8000
    # Baseline scenario
    base_kwargs = dict(K=120, L=6, J_true=2, delta=0.030, mismatch_sigma=0.0)

    # 1) JNR sweep: evaluate Pd at each JNR (threshold still robust over JNR grid)
    # Here each point changes only evaluation JNR; train/threshold once on baseline.
    sc = make_scenario(seed=seed0, **base_kwargs)
    methods, meta = learn_methods(sc, seed=seed0)
    thr = calibrate_robust(sc, methods, M=500, pfa=0.01, seed=seed0)
    for jnr in [10, 18, 26, 30]:
        pd_df, pfa_df = eval_pd_pfa(
            sc, methods, thr, SNR_dB=18, JNR_eval_dB=jnr, M=800, seed=seed0 + jnr
        )
        maxpfa = pfa_df.groupby("Method")["Pfa"].max().to_dict()
        for _, r in pd_df.iterrows():
            records.append(
                {
                    "Sweep": "JNR",
                    "Variable": "JNR_dB",
                    "Value": jnr,
                    "Method": r["Method"],
                    "Pd_at_18dB": float(r["Pd"]),
                    "MaxPfa_JNR10_30": float(maxpfa[r["Method"]]),
                    "J_true": sc.truep.shape[0],
                    "K": sc.K,
                    "L": sc.L,
                    "delta": base_kwargs["delta"],
                    "mismatch_sigma": base_kwargs["mismatch_sigma"],
                    "qpg_sin2": meta["qpg_sin2"],
                    "qpr_sin2": meta["qpr_sin2"],
                    "qpg_obj": meta["qpg_obj"],
                    "extra_dims": meta["extra_dims"],
                }
            )
        pfa_df["Sweep"] = "JNR"
        pfa_df["Value"] = jnr
        detail_pfa_frames.append(pfa_df)

    # 2) K sweep
    for i, K in enumerate([60, 120, 240]):
        run_one("K", "K", K, dict(base_kwargs, K=K), records, seed=seed0 + 100 + i)

    # 3) number of false targets
    for i, J in enumerate([1, 2, 3, 4]):
        run_one(
            "J", "J_true", J, dict(base_kwargs, J_true=J), records, seed=seed0 + 200 + i
        )

    # 4) overlap sweep: delta controls distance between true target and closest false target
    for i, delta in enumerate([0.012, 0.020, 0.030, 0.050, 0.080]):
        run_one(
            "Overlap",
            "delta",
            delta,
            dict(base_kwargs, delta=delta),
            records,
            seed=seed0 + 300 + i,
        )

    # 5) model mismatch sweep: sigma is channel phase perturbation std for jammer manifold
    for i, sig in enumerate([0.0, 0.12, 0.24, 0.36]):
        run_one(
            "Mismatch",
            "sigma_phi",
            sig,
            dict(base_kwargs, mismatch_sigma=sig),
            records,
            seed=seed0 + 400 + i,
        )

    df = pd.DataFrame(records)
    df.to_csv(out / "me_qs_round3_multiscenario_results.csv", index=False)
    if detail_pfa_frames:
        pd.concat(detail_pfa_frames, ignore_index=True).to_csv(
            out / "me_qs_round3_jnr_detail_pfa.csv", index=False
        )

    # Leaderboard per sweep/value excluding oracle
    non_oracle = df[df.Method != "Oracle-QS"].copy()
    idx = non_oracle.groupby(["Sweep", "Value"])["Pd_at_18dB"].idxmax()
    winners = non_oracle.loc[
        idx, ["Sweep", "Variable", "Value", "Method", "Pd_at_18dB", "MaxPfa_JNR10_30"]
    ].sort_values(["Sweep", "Value"])
    winners.to_csv(out / "me_qs_round3_winners.csv", index=False)

    # Aggregate summary: mean Pd across points and max Pfa across points
    agg = (
        df.groupby("Method")
        .agg(
            MeanPd=("Pd_at_18dB", "mean"),
            MinPd=("Pd_at_18dB", "min"),
            MaxPfa=("MaxPfa_JNR10_30", "max"),
        )
        .reset_index()
    )
    agg = agg.sort_values("MeanPd", ascending=False)
    agg.to_csv(out / "me_qs_round3_aggregate_summary.csv", index=False)

    # Compact plotting for each sweep
    plot_methods = [
        "Kelly/ASD",
        "Grid-QS",
        "PCA/NSJM-QS",
        "RJNS-wide-QS",
        "PSO-QS",
        "QPG-ME-QS",
        "QPR-ME-QS",
        "Oracle-QS",
    ]
    for sweep in ["JNR", "K", "J", "Overlap", "Mismatch"]:
        sub = df[df.Sweep == sweep]
        plt.figure(figsize=(8, 5))
        for m in plot_methods:
            d = sub[sub.Method == m].sort_values("Value")
            if len(d):
                plt.plot(d["Value"], d["Pd_at_18dB"], marker="o", label=m)
        plt.xlabel(sub["Variable"].iloc[0] if len(sub) else sweep)
        plt.ylabel("Pd at SNR=18 dB")
        plt.grid(alpha=0.3)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out / f"me_qs_round3_{sweep.lower()}_pd.png", dpi=180)
        plt.close()

    # Theoretical notes markdown
    notes = r"""
# Historical development notes retained for numerical reproducibility

QPR-ME-QS adds a data-aided residual guard to QPG-ME-QS. The guard is learned only from target-free learning cells and is admitted only when it is energetic and sufficiently separated from the target subspace.

Core detector statistic:

T = xw^H(P_C-P_B)xw / (1 + xw^H P_C^perp xw), C=[A,B].

Robust threshold in these experiments is eta_rob = max_{JNR in {10,18,26,30}} q_{0.99}(T | H0, JNR), which enforces empirical Pfa stability across the JNR grid.

Monte Carlo counts are moderate for fast algorithm development. Increase Mcal and Meval by 10x--50x for paper-grade curves.
"""
    (out / "me_qs_round3_notes.md").write_text(notes, encoding="utf-8")

    print("Aggregate summary:")
    print(agg.to_string(index=False))
    print("\nNon-oracle winners by scenario point:")
    print(winners.to_string(index=False))


if __name__ == "__main__":
    main()
