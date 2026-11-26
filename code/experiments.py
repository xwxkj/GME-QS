"""Synthetic evaluation, fixed experiment jobs, and raw-count collection."""
from dataclasses import asdict
from copy import copy
import time
import hashlib
import numpy as np
import simulation as sim
import detector as det
from samples import cuts_cached
from settings import (PROPOSED, JNR_GRID, SNR_DB, PFA, FAMILY_ERROR, scenarios,
                      CORE_CONTROL, QUANTILE_SCENES, WANG_SCENES, SEARCH_SCENES,
                      TRUE_ORDERS, calibration_study)
from inference import threshold_rank


class Streams:
    def __init__(self, root, scene, replicate):
        self.root, self.scene, self.replicate = int(root), int(scene), int(replicate)

    def __call__(self, stage, *coordinates):
        return int(np.random.SeedSequence([self.root, self.scene, self.replicate,
                                            int(stage), *map(int, coordinates)])
                   .generate_state(1, dtype=np.uint64)[0])

    def physical(self):
        return int(np.random.SeedSequence([self.root, self.scene, 0, 0])
                   .generate_state(1, dtype=np.uint64)[0])

    def record(self):
        return dict(root_seed=self.root, scene_stream=self.scene,
                    learning_record=self.replicate, physical_seed=self.physical(),
                    training_seed=self(10), learning_seed=self(11),
                    comparison_seed=self(2), search_seed=self(3))


def make_scene(model, streams):
    return sim.make_scenario(**model, physical_seed=streams.physical(),
                             training_seed=streams(10), learning_seed=streams(11))


def batches(n, size):
    for i, start in enumerate(range(0, n, size)):
        yield i, min(size, n-start)


def draw(sc, n, seed, *, h1=False, jnr=18, snr=SNR_DB):
    return cuts_cached(sc, n, H1=h1, SNR_dB=snr, JNR_dB=jnr, seed=seed, whitened=True)


def scores(method, y):
    out = np.asarray(method(y), float)
    if out.shape != (y.shape[1],) or not np.all(np.isfinite(out)):
        raise FloatingPointError("Invalid detector scores")
    return out


def score_bank(methods, y):
    """Reuse primitive branch scores within one common sample batch."""
    cache = {}

    def get(method):
        if method not in cache:
            if isinstance(method, det.NormalizedFusion):
                value = np.maximum.reduce([get(f) / a for f, a in
                                           zip(method.components, method.scales)])
                cache[method] = value
            else:
                cache[method] = scores(method, y)
        return cache[method]

    return {name: get(method) for name, method in methods.items()}


def calibrate(sc, methods, streams, budget, *, limits=None):
    limits = limits or {}
    thresholds = {name: -np.inf for name in methods}
    rows = []
    for state, jnr in enumerate(JNR_GRID):
        counts = {name: limits.get(name, budget.calibration) for name in methods}
        values = {name: [] for name in methods}
        # Identical full batches ensure all smaller budgets are nested prefixes.
        for i, n in batches(max(counts.values()), budget.batch):
            y = draw(sc, n, streams(5, state, i), jnr=jnr)
            for name, value in score_bank(methods, y).items():
                values[name].append(value)
        for name in methods:
            a = np.concatenate(values[name])[:counts[name]]
            rank = threshold_rank(len(a), PFA, FAMILY_ERROR, len(JNR_GRID))
            threshold = float(np.partition(a, rank - 1)[rank - 1])
            thresholds[name] = max(thresholds[name], threshold)
            rows.append(dict(method=name, jnr=jnr, calibration_count=len(a),
                             threshold_rule="tolerance", order_rank=rank,
                             state_quantile=threshold, grid_states=len(JNR_GRID),
                             family_error=FAMILY_ERROR))
    for row in rows:
        row["threshold"] = thresholds[row["method"]]
    return thresholds, rows


def evaluate(sc, methods, thresholds, streams, budget, jnr, *, reference=PROPOSED,
             snr=SNR_DB, equivalent=None):
    hits = {name: 0 for name in methods}
    pairs = {name: np.zeros(4, dtype=np.int64) for name in methods
             if name != reference and reference in methods}
    equivalent = equivalent or {}
    identity = {name: dict(method=name, equivalent=other,
                           max_absolute_error=0., decision_disagreements=0, trials=0)
                for name, other in equivalent.items()}

    def decisions(y):
        values = score_bank(methods, y)
        outcome = {name: value > thresholds[name] for name, value in values.items()}
        for name, other in equivalent.items():
            r = identity[name]
            r["max_absolute_error"] = max(r["max_absolute_error"],
                float(np.max(np.abs(values[name] - (1. + values[other])))))
            r["decision_disagreements"] += int(np.count_nonzero(outcome[name] != outcome[other]))
            r["trials"] += y.shape[1]
        return outcome

    start = time.perf_counter()
    for i, n in batches(budget.detection, budget.batch):
        y = draw(sc, n, streams(6, i), h1=True, jnr=jnr, snr=snr)
        outcome = decisions(y)
        for name, d in outcome.items():
            hits[name] += int(d.sum())
            if name in pairs:
                ref = outcome[reference]
                pairs[name] += np.bincount(2 * ref.astype(int) + d.astype(int), minlength=4)
    detection = [dict(method=k, hits=v, trials=budget.detection, pd=v / budget.detection)
                 for k, v in hits.items()]
    paired = []
    for name, (n00, n01, n10, n11) in pairs.items():
        paired.append(dict(reference=reference, comparison=name, n00=int(n00), n01=int(n01),
                           n10=int(n10), n11=int(n11), trials=budget.detection,
                           difference=float((n10 - n01) / budget.detection)))
    detection_seconds = time.perf_counter() - start
    null = []
    for state, j in enumerate(JNR_GRID):
        count = {name: 0 for name in methods}
        for i, n in batches(budget.audit, budget.batch):
            y = draw(sc, n, streams(7, state, i), jnr=j)
            for name, d in decisions(y).items():
                count[name] += int(d.sum())
        null.extend(dict(method=name, jnr=j, hits=h, trials=budget.audit, pfa=h / budget.audit)
                    for name, h in count.items())
    return dict(detection=detection, null=null, pairs=paired,
                detection_seconds=detection_seconds, identities=list(identity.values()))


def learning_digest(sc):
    h = hashlib.sha256()
    for a in (sc.R, sc.Sinv, sc.XLw, sc.B_true, sc.truep):
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def base_record(job, sc, streams, order, budget, metadata=None):
    return dict(job=job, configuration=asdict(budget), seeds=streams.record(),
                learning_sha256=learning_digest(sc),
                true_order=int(sc.B_true.shape[1]),assumed_order=order,
                target_parameters=sc.target.tolist(),true_parameters=sc.truep.tolist(),
                whitening=sc.whitening_metadata,detector=metadata or {},
                model=dict(Nr=sc.Nr,Nd=sc.Nd,K=sc.K,L=sc.L,rho=float(sc.R[0,1].real),
                           mismatch_sigma=sc.mismatch_sigma,learning_jnr=18.,
                           separation=float(sc.target[0]-sc.truep[0,0]),snr=SNR_DB),
                calibration_scope="conditional simulated model")


def compact_trace(trace):
    if not trace:
        return []
    rows=[]
    for stage in trace.get("populations",[]):
        for i,c in enumerate(stage["candidates"]):
            rows.append(dict(stage=stage["stage"],candidate=i,**c))
    return rows


def run_main(job, protocol, check=False):
    spec = scenarios()[job["scenario"]]
    budget = protocol.budget
    stream = Streams(protocol.root_seed, spec["index"], job["record"])
    sc = make_scene(spec["model"], stream)
    order = spec["model"]["J_true"]
    study = calibration_study(budget, check) if spec["index"] in QUANTILE_SCENES else ()
    start = time.perf_counter()
    methods, branches, meta, norm, trace = det.construct(
        sc, order, stream, budget.normalization,
        normalization_sizes=tuple(n for _, n, _ in study))
    methods[CORE_CONTROL] = branches["Core fusion"]
    construction = time.perf_counter() - start
    limits, variants = {}, []
    for tag, n, c in study:
        for role, full_name in (("Selected", PROPOSED), ("Core", CORE_CONTROL)):
            name = full_name if tag == "C" else f"{role} | {tag}"
            if tag != "C":
                methods[name] = (branches[f"Core fusion | {n}"]
                                 if role == "Core" or meta["selected"] == "Core fusion"
                                 else branches[meta["selected"]])
                limits[name] = c
            variants.append(dict(method=name, role=role, configuration=tag,
                                 normalization_count=n, calibration_count=c,
                                 threshold_rule="tolerance"))
    equivalent = {}
    if spec["index"] in WANG_SCENES:
        from wang import rank_one_methods
        methods.update(rank_one_methods(sc, order))
        equivalent = {"Wang 1S-HE (known B)": "Oracle-QS",
                      "Wang 1S-HE (PCA plug-in B)": "PCA-NS-QS"}
    thresholds, cal = calibrate(sc, methods, stream, budget, limits=limits)
    result = base_record(job, sc, stream, order, budget, meta)
    result.update(evaluate(sc, methods, thresholds, stream, budget, spec["jnr"],
                           equivalent=equivalent))
    result.update(evaluation_jnr=spec["jnr"], normalizers=norm, calibration=cal,
                  variants=variants, objective_evaluations=trace["objective_evaluations"],
                  construction_seconds=construction)
    return result


def order_model(true_order):
    model = scenarios()[8]["model"].copy()
    model["J_true"] = true_order
    return model


def run_order(job, protocol):
    model = order_model(job["true_order"])
    # Assumed order is excluded from every physical-data seed.
    stream = Streams(protocol.root_seed, 100 + job["true_order"], job["record"])
    sc = make_scene(model, stream)
    b = protocol.budget
    order = job["assumed_order"]
    methods, _, meta, norm, trace = det.construct(sc, order, stream, b.normalization)
    methods = {k: methods[k] for k in (PROPOSED, "PCA-NS-QS", "Grid-QS", "Oracle-QS")}
    thresholds, cal = calibrate(sc, methods, stream, b)
    result = base_record(job, sc, stream, order, b, meta)
    result.update(evaluation_jnr=18., normalizers=norm, calibration=cal,
                  objective_evaluations=trace["objective_evaluations"])
    result.update(evaluate(sc, methods, thresholds, stream, b, 18.))
    # This is a model-change stress test, separate from supplied-order error.
    # Reuse the fitted nominal detector and its thresholds, including the J=2 result.
    if job["true_order"] == order == 2:
        frozen = {k: v for k, v in methods.items() if k != "Oracle-QS"}
        frozen_thresholds = {k: thresholds[k] for k in frozen}
        test_records = []
        for test_order in (1, 2, 3, 4):
            if test_order == 2:
                record = {key: [dict(row) for row in result[key]
                                if "test_true_order" not in row
                                and row.get("method", row.get("comparison")) in frozen]
                          for key in ("detection", "null", "pairs")}
                test_stream = stream
                params = sc.truep
            else:
                actual = copy(sc)
                actual.truep = sim.true_params_from(test_order, model["delta"])
                actual.B_true = sim.B_from_params(actual.truep, sc.Nr, sc.Nd, phase=sc.phase)
                actual.Bw_true = sc.Sinv @ actual.B_true
                params = actual.truep
                test_stream = Streams(protocol.root_seed, 220 + test_order, job["record"])
                record = evaluate(actual, frozen, frozen_thresholds, test_stream, b, 18.)
            test_records.append(dict(test_true_order=test_order, seeds=test_stream.record(),
                                     true_parameters=params.tolist(),
                                     fitted_order=2, threshold=frozen_thresholds))
            for key in ("detection", "null", "pairs"):
                result[key].extend(dict(row, test_true_order=test_order)
                                   for row in record[key])
        result["frozen_tests"] = test_records
    return result


def projector_distance(a,b):
    qa,qb=sim.orth(a),sim.orth(b)
    cross=np.linalg.norm(qa.conj().T@qb,"fro")**2
    return float(np.sqrt(max(0.,qa.shape[1]+qb.shape[1]-2*cross)))


def search_metrics(sc,params,objective,evaluations,name):
    B=sim.B_from_params(params,sc.Nr,sc.Nd)
    Bw=sc.Sinv@B
    return dict(method=name,objective=float(objective),evaluations=int(evaluations),
                residual_fit=sim.fit_objective(np.asarray(params).ravel(),sc.XLw,sc.Sinv,sc.Nr,sc.Nd),
                quotient=sim.canonical_sin2(sc.Aw,Bw),rank=sim.orth(Bw).shape[1],
                projector_error=projector_distance(B,sc.B_true),parameters=np.asarray(params).tolist())


def run_search(job,protocol):
    spec=scenarios()[job["scenario"]]
    stream=Streams(protocol.root_seed,spec["index"],job["record"])
    sc=make_scene(spec["model"],stream)
    order=spec["model"]["J_true"]
    # Hold the optimizer seed fixed when learning data change.
    search_seed=Streams(protocol.root_seed,spec["index"],0)(31,job["search_index"])
    trace={}
    start=time.perf_counter()
    p,c=sim.me_qpg_search(sc,tau=.18,P=6,G=2,seed=search_seed,assumed_order=order,trace=trace)
    runtime=max(0., time.perf_counter()-start-trace["trace_seconds"])
    count=trace["objective_evaluations"]
    initial=np.array([x["parameters"] for x in trace["populations"][0]["candidates"]]).reshape(-1,2*order)
    rows=[dict(**search_metrics(sc,p,trace["returned_best_objective"],count,"Population profile search"),seconds=runtime)]
    for name,nstarts in (("Single-start coordinate search",1),("Multistart coordinate search",6)):
        start=time.perf_counter()
        pp,val,neval=det.local_control(sc,initial,count,starts=nstarts)
        rows.append(dict(**search_metrics(sc,pp,val,neval,name),seconds=time.perf_counter()-start))
    result=base_record(job,sc,stream,order,protocol.budget)
    candidate_rows=compact_trace(trace)
    best_basis=sim.B_from_params(p,sc.Nr,sc.Nd)
    for row in candidate_rows:
        candidate_basis=sim.B_from_params(row["parameters"],sc.Nr,sc.Nd)
        row["projector_error"]=projector_distance(candidate_basis,sc.B_true)
        row["distance_to_selected"]=projector_distance(candidate_basis,best_basis)
    result.update(search=rows,candidates=candidate_rows,optimizer_seed=search_seed,
                  calibration_scope="optimization only; no primary test")
    return result


def jobs(protocol, check=False):
    """Four experiment groups. Each task may evaluate several paired methods."""
    tasks = []

    def add(exp, **kw):
        tasks.append(dict(experiment=exp, **kw))

    selected = [2, 4, 8, 11, 13, 15, 18] if check else list(range(20))
    for s in selected:
        for r in range(protocol.main_records):
            add("E01", scenario=s, record=r)
    for d in (0, 1, 2):
        for r in range(protocol.wang_records):
            add("E02", intersection=d, primary_scale=1., record=r)
    for j in TRUE_ORDERS:
        for order in (j - 1, j, j + 1):
            for r in range(protocol.sensitivity_records):
                add("E03", true_order=j, assumed_order=order, record=r)
    for s in SEARCH_SCENES:
        for r in range(protocol.search_records):
            add("E04", scenario=s, record=r, search_index=0, axis="Learning records")
    for i, j in enumerate(tasks):
        j["id"] = f"{j['experiment']}-{i:04d}"
    return tasks


def execute(job, protocol, check=False):
    exp = job["experiment"]
    if exp == "E02":
        from wang import evaluate_case, algebra_checks
        result = evaluate_case(job, protocol, check=check)
        if job["intersection"] == 0 and job["record"] == 0:
            result["algebra_checks"] = algebra_checks(job, protocol)["algebra_checks"]
        return result
    if exp == "E01":
        return run_main(job, protocol, check=check)
    return {"E03": run_order, "E04": run_search}[exp](job, protocol)
