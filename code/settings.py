"""Experiment parameters. All configurations are saved with the result tables."""
from dataclasses import dataclass, asdict

VERSION = "1.1.0-rc2"
PROPOSED = "ME-SAGE-QS"
ROOT_SEED = 20261123
PFA = 0.01
JNR_GRID = (10.0, 18.0, 26.0, 30.0)
SNR_DB = 18.0
FAMILY_ERROR = 0.05


@dataclass(frozen=True)
class Budget:
    normalization: int = 20000
    calibration: int = 50000
    detection: int = 20000
    audit: int = 100000
    batch: int = 2000


@dataclass(frozen=True)
class Protocol:
    budget: Budget = Budget()
    main_records: int = 10
    sensitivity_records: int = 10
    search_records: int = 10
    wang_records: int = 10
    root_seed: int = ROOT_SEED

    def validate(self):
        for field, value in asdict(self.budget).items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"Invalid count: {field}")
        for name in ("main_records", "sensitivity_records", "search_records",
                     "wang_records"):
            if getattr(self, name) < 1:
                raise ValueError(f"Invalid count: {name}")


FORMAL = Protocol()
CHECK = Protocol(Budget(80, 1000, 120, 160, 100), 2, 2, 2, 2)


QUANTILE_SCENES = (2, 11)
WANG_SCENES = (11, 13, 15)
SEARCH_SCENES = (8, 11)
TRUE_ORDERS = (2, 4)
CORE_CONTROL = "Fixed core fusion"


def calibration_study(budget, check=False):
    small_n, small_c = (40, 600) if check else (800, 3000)
    return (("A", small_n, small_c),
            ("B", small_n, budget.calibration),
            ("C", budget.normalization, budget.calibration))


def scenarios():
    base = dict(Nr=10, Nd=8, K=120, L=6, J_true=2, delta=0.03,
                mismatch_sigma=0.0, rho=0.4, JNR_learn_dB=18)
    result = []
    sweeps = (
        ("JNR", (10, 18, 26, 30), None),
        ("K", (60, 120, 240), "K"),
        ("J", (1, 2, 3, 4), "J_true"),
        ("Separation", (0.012, 0.020, 0.030, 0.050, 0.080), "delta"),
        ("Mismatch", (0.0, 0.12, 0.24, 0.36), "mismatch_sigma"),
    )
    for group, values, field in sweeps:
        for value in values:
            model = base.copy()
            if field:
                model[field] = value
            result.append(dict(index=len(result), group=group, value=value,
                               model=model, jnr=float(value if group == "JNR" else 18)))
    return result


METHODS = {
    PROPOSED: ("Proposed", "Six-branch normalized maximum or pre-CUT geometry alternative"),
    "Kelly/ASD": ("Classical-form", "Target-only scatter-compatible Kelly statistic"),
    "AMF": ("Classical-form", "Target-only projected energy"),
    "ACE": ("Classical-form", "Target-only coherence"),
    "Grid-QS": ("Generic", "Coarse-grid plug-in nuisance basis, Kelly form"),
    "PCA-NS-QS": ("Generic", "Rank-J PCA plug-in nuisance basis, Wang 1S-HE equivalent when unregularized"),
    "PSO-QS": ("Generic", "PSO nuisance basis, Kelly form"),
    "WC-RAB-Kelly": ("Adapter", "Target-only hybrid denominator; not the original robust beamformer"),
    "CM-FPBF-AD": ("Shared branch control", "Wide-data coherence; identical to one core statistic before normalization; not a native implementation"),
    "PCPT-ISRJ-AD": ("Adapter", "Fine-grid nuisance projection, Kelly form; not native pulse processing"),
    "Oracle-QS": ("Known-B reference", "True nuisance span; not a universal upper bound"),
    CORE_CONTROL: ("Adaptivity control", "Same six normalized core statistics without geometry selection"),
}
COMPARISONS = tuple(k for k, v in METHODS.items()
                    if v[0] not in ("Proposed", "Known-B reference", "Adaptivity control"))
MAIN_METHODS = tuple(METHODS)
WANG_METHODS = tuple(f"Wang {step}S-HE ({basis})"
                     for basis in ("known B", "PCA plug-in B") for step in (1, 2))
METHODS.update({name: ("Wang common-model comparison",
                       "Single-CUT homogeneous reduction; conditional calibration")
                for name in WANG_METHODS})

# Stable identifiers are used instead of manuscript equation numbers during revision.
FORMULAS = [
    ("Q1", "II, observation model (1)-(3)", "Synthetic primary data, covariance training, target-free learning", "simulation.make_scenario; samples.cuts_cached"),
    ("Q2", "II, quotient residuals (4)-(9)", "e0=||(I-P_B)y||^2; e1=||(I-P_[A,B])y||^2; T_K=(e0-e1)/(K+e1) with covariance whitening", "comparisons.make_qs_cached"),
    ("Q3", "II, coherence (9)", "T_QC=(e0-e1)/e0, with numerical denominator floor", "comparisons.make_qs_cached"),
    ("L1", "III.A (10)-(16)", "Residual-fit objective plus finite target-separation penalty; retained population search", "simulation.me_qpg_search; simulation.local_profile_candidates"),
    ("L2", "III.B (17)-(19)", "Residual augmentation, principal subspace, wide subspace, bridge and geometry shift", "detector.construct"),
    ("L3", "III.B (20)-(21)", "Supplied order, quotient-preservation score, leading singular-energy fraction; six normalized statistics or one alternative", "detector.construct; detector.normalize"),
    ("C1", "IV, finite-grid calibration (24)-(26), revised", "Independent null normalization and final threshold; conservative order-statistic rank from binomial tail", "inference.threshold_rank; experiments.calibrate"),
    ("S1", "V, numerical evaluation", "Conditional binomial intervals and paired discordance counts; outer-record inference", "inference; experiments.evaluate"),
    ("W1", "Wang et al. (2020), eqs. (18), (33), (39)", "HE: W_1=(1+e0)/(1+e1)=1+T_K; W_2=e0-e1 in scatter units. PHE: W_2=e0/e1=1/(1-T_QC) (algebra only)", "wang.evaluate_case; wang.rank_one_methods; wang.algebra_checks"),
]

EXPERIMENTS = [
    ("E01", "Detection and false-alarm analysis", "Q1-Q3,L1-L3,C1,S1", "20 regimes, 10 independent records; fixed core control; three nested calibration configurations in two regimes", "Main, Main_summary, Main_pairs, Calibration_study, Quantile_summary, Quantile_scales, Branch_usage, Null; Fig01-Fig02"),
    ("E02", "Comparison with Wang et al. (2020)", "Q1-Q3,W1,C1,S1", "HE; exact intersection dimension 0,1,2; 10 records. Rank-one full-detector comparison reuses E01 records at three separations", "Wang, Wang_common, Wang_raw, Algebra, Rank_checks; Fig03-Fig04"),
    ("E03", "Sensitivity to nuisance-order mismatch", "Q1-Q3,L1-L3,C1,S1", "True order 2 or 4; supplied J-1,J,J+1; 10 matched records. Frozen detector/threshold at J=2 tested at actual J=1..4", "Order, Frozen, Detection, Null, Pairs; Fig05"),
    ("E04", "Multi-extremum search and stability", "L1,L2,S1", "Two regimes, 10 independent records; fixed optimizer seed across records; single-start, multistart and population search at equal objective-evaluation budget", "Search, Stability, Candidates, Candidate_stability, Candidate_summary (tables only)"),
]
