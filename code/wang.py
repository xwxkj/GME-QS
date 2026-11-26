"""Single-primary-snapshot comparison with Wang et al. (DSP 103, 2020)."""
import numpy as np
from dataclasses import asdict
from inference import threshold_rank
from settings import PFA, FAMILY_ERROR
from simulation import orth, make_cov
from experiments import Streams, batches
from comparisons import make_qs_cached


def complex_normal(rng, shape):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)


def bases(d, seed, n=12, p=3, r=4):
    """Construct fixed spaces with exact intersection dimension d."""
    if not 0<=d<=min(p,r):
        raise ValueError("Invalid intersection dimension")
    q,_=np.linalg.qr(complex_normal(np.random.default_rng(seed),(n,n)))
    a=q[:,:p]
    b=[q[:,i] for i in range(d)]
    for i in range(r-d):
        v=q[:,p+i]
        if d<p and i==0:
            # One nonzero principal angle; all common directions are exact.
            angle=np.deg2rad(25.)
            v=np.cos(angle)*q[:,d]+np.sin(angle)*v
        b.append(v)
    return a,np.column_stack(b)


def residuals(y,a,b):
    qb,qc=orth(b),orth(np.column_stack([a,b]))
    y0=y-qb@(qb.conj().T@y)
    y1=y-qc@(qc.conj().T@y)
    e0=np.sum(np.abs(y0)**2,axis=0)
    e1=np.sum(np.abs(y1)**2,axis=0)
    return e0,e1


def make_he_tests(a, b, scale=1.0):
    """Wang equations (18) and (33) for a single CUT.

    A covariance-whitened input uses scale=K; a scatter-whitened input uses 1.
    """
    qb = orth(b)
    qc = orth(np.column_stack([a, b]))

    def residual_energies(y):
        e0 = np.sum(np.abs(y - qb @ (qb.conj().T @ y))**2, axis=0)
        e1 = np.sum(np.abs(y - qc @ (qc.conj().T @ y))**2, axis=0)
        return e0, e1

    def one_step(y):
        e0, e1 = residual_energies(y)
        return (scale + e0) / (scale + e1)

    def two_step(y):
        e0, e1 = residual_energies(y)
        return np.maximum(e0 - e1, 0.) / scale

    return one_step, two_step


def rank_one_methods(sc, order):
    """Common-domain tests using the same covariance and learning record as E01."""
    u, _, _ = np.linalg.svd(sc.XLw, full_matrices=False)
    methods = {}
    for label, b in (("known B", sc.Bw_true), ("PCA plug-in B", u[:, :order])):
        one, two = make_he_tests(sc.Aw, b, float(sc.K))
        methods[f"Wang 1S-HE ({label})"] = one
        methods[f"Wang 2S-HE ({label})"] = two
    return methods


def evaluate_case(job, protocol, check=False):
    """Higher-rank fixed-space comparison in a homogeneous environment.

    The manifold learner is tested separately on the rank-one common model.
    """
    budget = protocol.budget
    d = job["intersection"]
    n, p, r, k, l = 12, 3, 4, 24, 12
    stream = Streams(protocol.root_seed, 300 + d, job["record"])
    A, B = bases(d, stream.physical(), n, p, r)
    R = make_cov(n, .4)
    chol = np.linalg.cholesky(R)
    Z = chol @ complex_normal(np.random.default_rng(stream(10)), (n, k))
    S = Z @ Z.conj().T
    W = np.linalg.solve(np.linalg.cholesky(S), np.eye(n))
    rng = np.random.default_rng(stream(11))
    XL = chol @ complex_normal(rng, (n, l)) + B @ complex_normal(rng, (r, l)) * np.sqrt(10**1.8)
    U, _, _ = np.linalg.svd(W @ XL, full_matrices=False)
    Aw, Bw = W @ A, W @ B
    candidates = {"Known B": Bw, "PCA plug-in B": U[:, :r]}
    methods = {}
    for case, basis in candidates.items():
        one, two = make_he_tests(Aw, basis)
        methods[case, "Wang 1S-HE"] = one
        methods[case, "Wang 2S-HE"] = two
        methods[case, "QS Kelly"] = make_qs_cached(Aw, basis, "kelly", kelly_constant=1.)
    noise = W @ chol

    def samples(count, seed, snr=None):
        rng = np.random.default_rng(seed)
        y = noise @ complex_normal(rng, (n, count))
        y += Bw @ complex_normal(rng, (r, count)) * np.sqrt(10**1.8)
        if snr is not None:
            y += Aw @ complex_normal(rng, (p, count)) * np.sqrt(10**(snr / 10) / p)
        return y

    def bank(y):
        values = {key: method(y) for key, method in methods.items()}
        if not all(np.all(np.isfinite(v)) for v in values.values()):
            raise FloatingPointError("Nonfinite Wang statistic")
        return values

    cal = {key: [] for key in methods}
    for i, count in batches(budget.calibration, budget.batch):
        for key, values in bank(samples(count, stream(5, i))).items():
            cal[key].append(values)
    rank = threshold_rank(budget.calibration, PFA, FAMILY_ERROR, 1)
    thresholds = {key: float(np.partition(np.concatenate(v), rank - 1)[rank - 1])
                  for key, v in cal.items()}
    null = {key: 0 for key in methods}
    algebra = []

    def compare_samples(stage, count_total, seed, snr=None):
        hits = {key: 0 for key in methods}
        errors = {case: 0. for case in candidates}
        disagreements = {case: 0 for case in candidates}
        for i, count in batches(count_total, budget.batch):
            values = bank(samples(count, seed(i), snr))
            outcome = {key: v > thresholds[key] for key, v in values.items()}
            for key, decision in outcome.items():
                hits[key] += int(decision.sum())
            for case in candidates:
                one, qs = (case, "Wang 1S-HE"), (case, "QS Kelly")
                errors[case] = max(errors[case], float(np.max(np.abs(values[one] - 1. - values[qs]))))
                disagreements[case] += int(np.count_nonzero(outcome[one] != outcome[qs]))
        for case in candidates:
            algebra.append(dict(basis=case, identity="HE: Wang 1S = 1 + QS Kelly",
                                stage=stage, snr=snr, decision_disagreements=disagreements[case],
                                trials=count_total, max_absolute_error=errors[case]))
        return hits

    null = compare_samples("H0 audit", budget.audit, lambda i: stream(7, i))
    rows = []
    for index, snr in enumerate((0., 10., 20.) if check else (0., 5., 10., 15., 20.)):
        hits = compare_samples("H1 detection", budget.detection,
                               lambda i: stream(6, index, i), snr)
        for case, name in methods:
            key = case, name
            rows.append(dict(basis=case, method=name, snr=snr, hits=hits[key],
                             trials=budget.detection, pd=hits[key] / budget.detection,
                             null_hits=null[key], null_trials=budget.audit,
                             pfa=null[key] / budget.audit, threshold=thresholds[key],
                             order_rank=rank, calibration_count=budget.calibration,
                             model_match="HE", effective_target_rank=p-d))
    effective = p + r - orth(np.column_stack([A, B])).shape[1]
    if effective != d:
        raise AssertionError("Incorrect intersection dimension")
    return dict(job=job, configuration=asdict(budget), seeds=stream.record(),
                model=dict(N=n, target_rank=p, nuisance_rank=r, secondary=k, learning=l,
                           intersection=d, effective_target_rank=p-d, rho=.4,
                           angle_degrees=25., nuisance_power_db=18., primary_scale=1.),
                wang=rows, algebra=algebra,
                calibration_scope="fixed spaces, unregularized scatter, single CUT")


def algebra_checks(job, protocol):
    """Check the rank boundary and scatter/covariance identities on local hardware."""
    rng=np.random.default_rng(protocol.root_seed+709)
    n,p,r,k=12,3,4,24
    rows=[]
    for d in range(4):
        for repetition in range(20):
            a,b=bases(d,int(rng.integers(1,2**63)),n,p,r)
            z=complex_normal(rng,(n,k));s=z@z.conj().T
            w=np.linalg.solve(np.linalg.cholesky(s),np.eye(n))
            x=complex_normal(rng,(n,5));y,aw,bw=w@x,w@a,w@b
            e0,e1=residuals(y,aw,bw)
            tk=make_qs_cached(aw,bw,"kelly",kelly_constant=1.)(y)
            tq=make_qs_cached(aw,bw,"qace")(y)
            cov_k=make_qs_cached(np.sqrt(k)*aw,np.sqrt(k)*bw,"kelly",kelly_constant=k)(np.sqrt(k)*y)
            effective=orth(np.column_stack([aw,bw])).shape[1]-orth(bw).shape[1]
            row=dict(intersection=d,repetition=repetition,effective_target_rank=effective,
                     he_error=float(np.max(np.abs(1+tk-(1+e0)/(1+e1)))),
                     coherence_error=float(np.max(np.abs(1/(1-tq)-e0/e1))),
                     covariance_scale_error=float(np.max(np.abs(tk-cov_k))),
                     maximum_quotient_statistic=float(np.max(tk)))
            if effective!=p-d or max(row[k] for k in ("he_error","coherence_error","covariance_scale_error"))>1e-8:
                raise AssertionError("Fixed-space identity failed")
            if d==p and row["maximum_quotient_statistic"]>1e-12:
                raise AssertionError("Contained target must have zero quotient dimension")
            rows.append(row)
    return dict(job=job,configuration=asdict(protocol.budget),seeds={"algebra_seed":protocol.root_seed+709},
                model={"N":n,"target_rank":p,"nuisance_rank":r,"secondary":k},
                algebra_checks=rows,calibration_scope="algebra and rank checks only")
