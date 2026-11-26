"""ME-SAGE-QS branch construction and fixed geometry selection."""
import numpy as np
import simulation as sim
import comparisons as cmp
from samples import cuts_cached
from settings import JNR_GRID, PROPOSED
from inference import quantile_interval

CORE = ("ME-Parametric", "ME-Residual", "ME-Bridge-K", "ME-Bridge-QC",
        "Wide-Data-K", "Wide-Data-QC")


def fit_score(sc, x, tau=0.18):
    p = np.asarray(x).reshape(-1, 2)
    f = sim.fit_objective(p.ravel(), sc.XLw, sc.Sinv, sc.Nr, sc.Nd)
    s = sim.canonical_sin2(sc.Aw, sim.build_Bw(p, sc.Sinv, sc.Nr, sc.Nd))
    return f + (0.0 if s >= tau else 2.0 + 20.0 * (tau - s)**2)


def local_control(sc, initial, budget, tau=0.18, starts=1):
    """Independent coordinate-descent starts under a common evaluation budget."""
    initial = np.asarray(initial, float)
    if starts < 1 or budget < starts:
        raise ValueError("Insufficient objective budget")
    pool = initial[:1].copy() if starts == 1 else initial.copy()
    values = np.array([fit_score(sc, p, tau) for p in pool])
    count = len(values)
    if budget < count:
        raise ValueError("Budget smaller than initial screening cost")
    keep = np.argsort(values, kind="stable")[:starts]
    pool, values = pool[keep].copy(), values[keep].copy()
    starts = len(pool)
    steps = np.full(starts, 0.10)
    dim = pool.shape[1]
    cursor = np.zeros(starts, dtype=int)
    improved = np.zeros(starts, dtype=bool)
    while count < budget:
        for j in range(starts):
            if count >= budget:
                break
            index = cursor[j] % (2 * dim)
            coordinate, direction = index // 2, (-1 if index % 2 else 1)
            trial = pool[j].copy()
            trial[coordinate] = np.clip(trial[coordinate] + direction * steps[j], 0, 1)
            value = fit_score(sc, trial, tau)
            count += 1
            if value < values[j]:
                pool[j], values[j], improved[j] = trial, value, True
            cursor[j] += 1
            if cursor[j] % (2 * dim) == 0:
                steps[j] *= 0.75 if improved[j] else 0.5
                improved[j] = False
                steps[j] = max(steps[j], 1e-6)
    i = int(np.argmin(values))
    return pool[i].reshape(-1, 2), float(values[i]), count


class NormalizedFusion:
    def __init__(self, branches, scales, names=CORE):
        self.components = tuple(branches[name] for name in names)
        self.scales = tuple(scales[name] for name in names)

    def __call__(self, y):
        return np.maximum.reduce([f(y) / a for f, a in zip(self.components, self.scales)])


def normalize(sc, branches, count, seed, names=CORE, extra_counts=()):
    """Estimate branch scales on nested prefixes of independent null samples."""
    counts = sorted(set((count, *extra_counts)))
    if min(counts) < 1 or max(counts) != count:
        raise ValueError("Invalid normalization sample sizes")
    quantiles = {n: {} for n in counts}
    rows = []
    for index, name in enumerate(names):
        for g, jnr in enumerate(JNR_GRID):
            y = cuts_cached(sc, count, JNR_dB=jnr, seed=seed(4, index, g), whitened=True)
            values = branches[name](y)
            for n in counts:
                q = float(np.quantile(values[:n], .99, method="linear"))
                quantiles[n].setdefault(name, []).append(q)
                lo, hi = quantile_interval(values[:n])
                rows.append(dict(branch=name, jnr=jnr, count=n, quantile=q,
                                 quantile_method="linear", quantile_ci_low=lo,
                                 quantile_ci_high=hi))
    scales = {n: {name: max(max(q), 1e-12) for name, q in by_name.items()}
              for n, by_name in quantiles.items()}
    for row in rows:
        row["normalizer"] = scales[row["count"]][row["branch"]]
    return {n: NormalizedFusion(branches, scales[n], names) for n in counts}, rows


def construct(sc, order, seed, normalization_count, *, tau=.18,
              normalization_sizes=()):
    """Construct one detector without reading any primary test samples."""
    order = cmp.resolve_assumed_order(sc, order)
    # K is the additive constant for covariance-whitened Kelly statistics.
    base, _, estimates = cmp.build_methods(sc, seed(2), assumed_order=order,
                                           kelly_constant=float(sc.K))
    trace = {}
    params, coarse = sim.me_qpg_search(sc, tau=tau, P=6, G=2, seed=seed(3),
                                       assumed_order=order, trace=trace)
    B = sim.build_Bw(params, sc.Sinv, sc.Nr, sc.Nd)
    Bc = sim.build_Bw(coarse, sc.Sinv, sc.Nr, sc.Nd)
    residual, added = sim.residual_augmented_B(sc, B, tau_res=.15 if tau else 0,
                                               max_extra=1, energy_ratio_thresh=.48)
    U, sv, _ = np.linalg.svd(sc.XLw, full_matrices=False)
    principal = U[:, :min(order, U.shape[1])]
    wide = U[:, :min(order+2, U.shape[1])]
    Qa = sim.orth(sc.Aw)
    PA = Qa @ Qa.conj().T
    fine = sim.build_Bw(estimates["fine"], sc.Sinv, sc.Nr, sc.Nd)
    deterministic_coarse = sim.build_Bw(estimates["coarse"], sc.Sinv, sc.Nr, sc.Nd)
    bridge = sim.orth(np.column_stack([Bc, wide]))
    geometry_bridge = sim.orth(np.column_stack([deterministic_coarse, wide]))
    protected = sim.orth(principal - .001 * PA @ principal)
    shift_parameters = estimates["fine"].copy()
    for i, p in enumerate(shift_parameters):
        d = p - sc.target
        if np.linalg.norm(d) < 1e-9:
            d = np.array([1.0, 0.0])
        shift_parameters[i] = np.clip(p + .004 * np.array([d[1], -d[0]]) /
                                      (np.linalg.norm(d)+1e-12), .02, .98)
    shift = sim.build_Bw(shift_parameters, sc.Sinv, sc.Nr, sc.Nd)
    basis = {"ME-Parametric": (B, "kelly"), "ME-Residual": (residual, "kelly"),
             "ME-Bridge-K": (bridge, "kelly"), "ME-Bridge-QC": (bridge, "qace"),
             "Wide-Data-K": (wide, "kelly"), "Wide-Data-QC": (wide, "qace"),
             "PCA-protected": (protected, "kelly"),
             "Geometry-bridge QC": (geometry_bridge, "qace"),
             "Geometry-shift QC": (shift, "qace")}
    branches = {name: cmp.make_qs_cached(sc.Aw, b, kind, kelly_constant=float(sc.K))
                for name, (b, kind) in basis.items()}
    base["CM-FPBF-AD"] = branches["Wide-Data-QC"]
    base["PCPT-ISRJ-AD"] = cmp.make_qs_cached(sc.Aw, fine, "kelly",
                                               kelly_constant=float(sc.K))
    score = sim.canonical_sin2(sc.Aw, fine)
    concentration = float(sv[0]**2 / (np.sum(sv**2)+1e-12))
    name = "Core fusion"
    if order == 3:
        name = "Geometry-bridge QC"
    elif order == 2:
        if .15 <= score < .22 and concentration > .68:
            name = "PCA-protected"
        elif score < .04:
            name = "Geometry-bridge QC"
        elif score < .06:
            name = "Geometry-shift QC"
    fusions, norm_rows = normalize(sc, branches, normalization_count, seed,
                                   extra_counts=normalization_sizes)
    for n, fusion in fusions.items():
        branches[f"Core fusion | {n}"] = fusion
    branches["Core fusion"] = fusions[normalization_count]
    base[PROPOSED] = branches[name]
    metadata = dict(selected=name, assumed_order=order, geometry_score=score,
                    energy_concentration=concentration, residual_added=int(added),
                    fitted_parameters=np.asarray(params).tolist(),
                    coarse_parameters=np.asarray(coarse).tolist(),
                    protected_objective=float(fit_score(sc, params, tau)),
                    parametric_quotient=float(sim.canonical_sin2(sc.Aw, B)),
                    parametric_rank=int(sim.orth(B).shape[1]),
                    branch_ranks={k:int(sim.orth(b).shape[1]) for k,(b,_) in basis.items()},
                    branch_quotient={k:sim.canonical_sin2(sc.Aw,b) for k,(b,_) in basis.items()},
                    whitening=sc.whitening_metadata)
    return base, branches, metadata, norm_rows, trace
