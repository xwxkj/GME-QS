"""Tables and publication figures generated from the same experiment records."""
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import xlsxwriter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from settings import (PROPOSED, METHODS, COMPARISONS, FORMULAS, EXPERIMENTS,
                      PFA, MAIN_METHODS, CORE_CONTROL, WANG_METHODS,
                      QUANTILE_SCENES, WANG_SCENES, scenarios)
from inference import interval, upper, paired, outer_interval, outer_pvalue, holm

BLUE="#235B86"; TEAL="#258C83"; ORANGE="#C46E38"; PURPLE="#79639D"
GRAY="#717982"; PALETTE=(BLUE,TEAL,ORANGE,PURPLE,"#BE9B48",GRAY)
GROUPS=("JNR","K","J","Separation","Mismatch")


def configure_font(strict=True):
    family="Times New Roman"
    try:
        file=font_manager.findfont(font_manager.FontProperties(family=family),fallback_to_default=False)
        actual=font_manager.FontProperties(fname=file).get_name()
        if actual.casefold()!=family.casefold():
            raise ValueError(actual)
    except (ValueError,RuntimeError):
        if strict:
            raise RuntimeError("Times New Roman is not installed or visible to Matplotlib. Install/activate it, restart Python, then run again.") from None
        family="Liberation Serif"
        file=font_manager.findfont(font_manager.FontProperties(family=family))
    plt.rcParams.update({"font.family":family,"font.size":9,"axes.labelsize":10,
                         "axes.titlesize":10,"xtick.labelsize":8,"ytick.labelsize":8,
                         "legend.fontsize":8,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.7,"grid.alpha":.22,"grid.linewidth":.55,
                         "pdf.fonttype":42,"ps.fonttype":42,"savefig.facecolor":"white",
                         "axes.unicode_minus":True, "mathtext.fontset":"custom",
                         "mathtext.rm":family,"mathtext.it":family+":italic",
                         "mathtext.bf":family+":bold", "mathtext.fallback":None})
    return {"font":family,"font_file":Path(file).name,"font_sizes_pt":[8,10]}


def context(record):
    j=record["job"]
    row=dict(job_id=j["id"],experiment=j["experiment"],record=j["record"])
    if "scenario" in j:
        s=scenarios()[j["scenario"]]
        row.update(scenario=j["scenario"],sweep=s["group"],value=s["value"],
                   scenario_label=f"{s['group']}={s['value']:g}")
    for name in ("case","true_order","assumed_order","intersection","primary_scale","axis","search_index"):
        if name in j: row[name]=j[name]
    row.setdefault("true_order",record.get("true_order")); row.setdefault("assumed_order",record.get("assumed_order"))
    row["selected"]=record.get("detector",{}).get("selected")
    row["formula_ids"] = next(e[2] for e in EXPERIMENTS if e[0] == j["experiment"])
    return row


def flatten(records):
    sheets=defaultdict(list)
    for record in records:
        ctx=context(record)
        d=record.get("detector",{})
        rec={**ctx,**record.get("seeds",{}),**record.get("configuration",{}),
             **record.get("model",{}),"calibration_scope":record.get("calibration_scope"),
             "geometry_score":d.get("geometry_score"),"energy_concentration":d.get("energy_concentration"),
             "parametric_rank":d.get("parametric_rank"),"residual_added":d.get("residual_added"),
             "objective_evaluations":record.get("objective_evaluations"),
             "optimizer_seed":record.get("optimizer_seed"),
             "learning_sha256":record.get("learning_sha256"),
             "whitening_floor":record.get("whitening",{}).get("eigenvalue_floor"),
             "floored_eigenvalues":record.get("whitening",{}).get("floored_eigenvalues"),
             "target_parameters":record.get("target_parameters"),"true_parameters":record.get("true_parameters"),
             "fitted_parameters":d.get("fitted_parameters"),"coarse_parameters":d.get("coarse_parameters"),
             "branch_ranks":d.get("branch_ranks"),"branch_quotient":d.get("branch_quotient"),
             "evaluation_jnr":record.get("evaluation_jnr"),
             "construction_seconds":record.get("construction_seconds"),"detection_seconds":record.get("detection_seconds")}
        sheets["Records"].append(rec)
        for name,key in (("Detection","detection"),("Null","null"),("Pairs","pairs"),
                         ("Normalizers","normalizers"),("Calibration","calibration"),
                         ("Search","search"),("Candidates","candidates"),("Variants","variants"),
                         ("Wang_raw","wang"),("Algebra","algebra"),("Algebra","identities"),
                         ("Rank_checks","algebra_checks"),("Frozen_config","frozen_tests")):
            rows=record.get(key,[])
            for r in rows:
                item={**ctx,**r}
                if key in ("detection","null"):
                    lo,hi=interval(r["hits"],r["trials"])
                    item.update(cp_low=lo,cp_high=hi)
                    if key=="null":
                        item["upper95_four_states"]=upper(r["hits"],r["trials"],.05/4)
                elif key=="normalizers":
                    item["expected_upper_tail_count"]=r["count"]*.01
                    lo, hi = r.get("quantile_ci_low"), r.get("quantile_ci_high")
                    item["relative_ci_width"] = ((hi-lo)/max(abs(r["quantile"]),1e-12)
                                                   if lo is not None and hi is not None else None)
                elif key == "wang":
                    item["pd_cp_low"], item["pd_cp_high"] = interval(r["hits"],r["trials"])
                    item["pfa_cp_low"], item["pfa_cp_high"] = interval(r["null_hits"],r["null_trials"])
                elif key=="pairs":
                    item.update(paired([r[k] for k in ("n00","n01","n10","n11")]))
                sheets[name].append(item)
    return sheets


def group(rows,fields):
    out=defaultdict(list)
    for row in rows:
        out[tuple(row.get(f) for f in fields)].append(row)
    return out


def aggregate_detection(sheets, exp, keys, predicate=lambda r: True):
    det = [r for r in sheets["Detection"] if r["experiment"] == exp and predicate(r)]
    nul = [r for r in sheets["Null"] if r["experiment"] == exp and predicate(r)]
    fields = [*keys, "method"]
    ng = group(nul, fields)
    result = []
    for key, rows in group(det, fields).items():
        record = dict(zip(fields, key))
        stat = outer_interval([r["pd"] for r in rows], (0, 1))
        nrows = ng[key]
        state_means = [np.mean([r["pfa"] for r in rr])
                       for rr in group(nrows, ["jnr"]).values()]
        record.update(records=stat["records"], mean_pd=stat["mean"], sd_pd=stat["sd"],
                      pd_low=stat["low"], pd_high=stat["high"],
                      max_mean_state_pfa=float(max(state_means)),
                      max_record_state_pfa=max(r["pfa"] for r in nrows),
                      max_conditional_upper=max(r["upper95_four_states"] for r in nrows))
        result.append(record)
    return result


def aggregate_pairs(sheets, comparisons):
    result = []
    rows = [r for r in sheets["Pairs"] if r["experiment"] == "E01"
            and r["comparison"] in comparisons]
    fields = ["scenario", "sweep", "value", "comparison"]
    for key, rs in group(rows, fields).items():
        diff = [r["difference"] for r in rs]
        stat = outer_interval(diff, (-1, 1))
        result.append(dict(zip(fields, key)) |
                      dict(records=stat["records"], mean_difference=stat["mean"],
                           sd_difference=stat["sd"], difference_low=stat["low"],
                           difference_high=stat["high"], outer_t_p=outer_pvalue(diff)))
    for r, p in zip(result, holm([r["outer_t_p"] for r in result])):
        r["holm_p"] = p
    return result


def summaries(records):
    sheets = flatten(records)
    scene_fields = ["scenario", "sweep", "value"]
    sheets["Main"] = aggregate_detection(sheets, "E01", scene_fields,
                                         lambda r: r["method"] in MAIN_METHODS)
    sheets["Order"] = aggregate_detection(sheets, "E03", ["true_order", "assumed_order"],
                                          lambda r: "test_true_order" not in r)
    sheets["Frozen"] = aggregate_detection(sheets, "E03", ["test_true_order"],
                                           lambda r: "test_true_order" in r)
    sheets["Main_pairs"] = aggregate_pairs(sheets, (*COMPARISONS, CORE_CONTROL))
    sheets["Wang_common_pairs"] = aggregate_pairs(sheets, WANG_METHODS)
    main = []
    main_pairs = {(r["scenario"], r["comparison"]): r for r in sheets["Main_pairs"]}
    for (s, g, v), rows in group(sheets["Main"], scene_fields).items():
        byname = {r["method"]: r for r in rows}
        p = byname[PROPOSED]
        best = max((byname[x] for x in COMPARISONS), key=lambda r: r["mean_pd"])
        cp = main_pairs[s, CORE_CONTROL]
        main.append(dict(scenario=s, sweep=g, value=v, records=p["records"],
                         mean_pd=p["mean_pd"], pd_low=p["pd_low"], pd_high=p["pd_high"],
                         best_observed=best["method"], comparison_pd=best["mean_pd"],
                         reference_pd=byname["Oracle-QS"]["mean_pd"],
                         empirical_margin=p["mean_pd"]-best["mean_pd"],
                         fixed_core_pd=byname[CORE_CONTROL]["mean_pd"],
                         core_margin=cp["mean_difference"], core_low=cp["difference_low"],
                         core_high=cp["difference_high"],
                         max_mean_state_pfa=p["max_mean_state_pfa"],
                         max_record_state_pfa=p["max_record_state_pfa"],
                         max_conditional_upper=p["max_conditional_upper"]))
    sheets["Main_summary"] = sorted(main, key=lambda r: r["scenario"])
    if main:
        sheets["Overall"] = [dict(scenarios=len(main),
            positive_point_estimates=sum(r["empirical_margin"] > 0 for r in main),
            zero_point_estimates=sum(r["empirical_margin"] == 0 for r in main),
            negative_point_estimates=sum(r["empirical_margin"] < 0 for r in main),
            mean_pd=float(np.mean([r["mean_pd"] for r in main])),
            mean_empirical_margin=float(np.mean([r["empirical_margin"] for r in main])),
            minimum_empirical_margin=min(r["empirical_margin"] for r in main),
            maximum_observed_false_alarm=max(r["max_record_state_pfa"] for r in main))]
    branches = []
    all_main = [r for r in sheets["Records"] if r["experiment"] == "E01"]
    for key, rs in group(all_main, scene_fields).items():
        for (branch,), bs in group(rs, ["selected"]).items():
            branches.append(dict(zip(scene_fields, key)) |
                            dict(branch=branch, count=len(bs), records=len(rs), fraction=len(bs)/len(rs)))
    sheets["Branch_usage"] = branches

    variants = {(r["scenario"], r["method"]): r for r in sheets["Variants"]}
    study = aggregate_detection(sheets, "E01", scene_fields,
                                lambda r: (r["scenario"], r["method"]) in variants)
    for row in study:
        v = variants[row["scenario"], row["method"]]
        row.update({k: v[k] for k in ("role", "configuration", "normalization_count",
                                     "calibration_count", "threshold_rule")})
    sheets["Calibration_study"] = study
    qscale = []
    for key, rs in group([r for r in sheets["Normalizers"] if r["experiment"] == "E01"
                          and r["scenario"] in QUANTILE_SCENES],
                         ["job_id", "scenario", "record", "branch", "jnr"]).items():
        ref = max(rs, key=lambda r: r["count"])["quantile"]
        for r in rs:
            qscale.append(dict(zip(["job_id", "scenario", "record", "branch", "jnr"], key)) |
                          dict(count=r["count"], quantile=r["quantile"], reference_quantile=ref,
                               relative_difference=abs(r["quantile"]-ref)/max(abs(ref),1e-12),
                               relative_ci_width=r["relative_ci_width"]))
    sheets["Quantile_scales"] = qscale
    quantile_summary = []
    for (scenario, count), rows in sorted(group(qscale, ["scenario", "count"]).items()):
        widths = [r["relative_ci_width"] for r in rows if r["relative_ci_width"] is not None]
        setting = scenarios()[scenario]
        quantile_summary.append(dict(
            scenario=scenario, sweep=setting["group"], value=setting["value"],
            normalization_count=count, intervals=len(rows), finite_intervals=len(widths),
            median_relative_ci_width_pct=100*float(np.median(widths)) if widths else None))
    sheets["Quantile_summary"] = quantile_summary

    common = aggregate_detection(sheets, "E01", scene_fields,
        lambda r: r["scenario"] in WANG_SCENES and r["method"] in (PROPOSED, *WANG_METHODS))
    for row in common:
        matched = [r for r in all_main if r["scenario"] == row["scenario"]]
        row["regularized_records"] = sum(r["floored_eigenvalues"] > 0 for r in matched)
        row["experiment"] = "E02 (reused E01)"
    sheets["Wang_common"] = common
    wang = []
    fields = ["intersection", "basis", "method", "snr"]
    for key, rows in group(sheets["Wang_raw"], fields).items():
        pd = outer_interval([r["pd"] for r in rows], (0, 1))
        pfa = outer_interval([r["pfa"] for r in rows], (0, 1))
        wang.append(dict(zip(fields, key)) |
                    dict(records=pd["records"], mean_pd=pd["mean"], pd_low=pd["low"],
                         pd_high=pd["high"], mean_pfa=pfa["mean"],
                         max_record_pfa=max(r["pfa"] for r in rows)))
    sheets["Wang"] = wang

    stability = []
    fields = ["scenario", "sweep", "value", "method"]
    for key, rs in group(sheets["Search"], fields).items():
        row = dict(zip(fields, key))
        for metric in ("objective", "projector_error", "seconds", "evaluations", "residual_fit", "quotient"):
            for k, v in outer_interval([r[metric] for r in rs]).items():
                row[f"{metric}_{k}"] = v
        stability.append(row)
    sheets["Stability"] = stability
    import simulation as sim
    from itertools import combinations
    candidates = [r for r in sheets["Candidates"] if r["stage"] == "generation_2"]
    distances = []
    for (s,), rr in group(candidates, ["scenario"]).items():
        sets = []
        model = scenarios()[s]["model"]
        for (job_id,), rs in group(rr, ["job_id"]).items():
            bases = [sim.orth(sim.B_from_params(r["parameters"], model["Nr"], model["Nd"])) for r in rs]
            sets.append((job_id, bases))
        for (ida, aa), (idb, bb) in combinations(sets, 2):
            distance = np.array([[np.sqrt(max(0., a.shape[1]+b.shape[1]
                                -2*np.linalg.norm(a.conj().T @ b, "fro")**2)) for b in bb] for a in aa])
            distances.append(dict(scenario=s, record_a=ida, record_b=idb,
                symmetric_mean_nearest_distance=float((distance.min(axis=0).mean()+distance.min(axis=1).mean())/2),
                symmetric_max_nearest_distance=float(max(distance.min(axis=0).max(), distance.min(axis=1).max()))))
    sheets["Candidate_stability"] = distances
    candidate_summary = []
    for (scenario,), rows in sorted(group(distances, ["scenario"]).items()):
        setting = scenarios()[scenario]
        nearest = np.array([r["symmetric_mean_nearest_distance"] for r in rows])
        maximum = np.array([r["symmetric_max_nearest_distance"] for r in rows])
        candidate_summary.append(dict(
            scenario=scenario, sweep=setting["group"], value=setting["value"],
            record_pairs=len(rows), mean_nearest_distance=float(nearest.mean()),
            sd_nearest_distance=float(nearest.std(ddof=1)) if len(rows)>1 else None,
            mean_max_nearest_distance=float(maximum.mean()),
            sd_max_nearest_distance=float(maximum.std(ddof=1)) if len(rows)>1 else None))
    sheets["Candidate_summary"] = candidate_summary
    return sheets


def write_workbook(path,sheets,manifest,protocol):
    wb=xlsxwriter.Workbook(path,{"strings_to_formulas":False,"strings_to_urls":False,"constant_memory":True})
    wb.set_properties({"title":"ME-SAGE-QS numerical experiments","comments":"Generated from the recorded numerical trials."})
    font="Times New Roman"
    header=wb.add_format(dict(font_name=font,font_size=10,bold=True,bg_color="#24445C",font_color="white",text_wrap=True,valign="vcenter"))
    normal=wb.add_format(dict(font_name=font,font_size=10,valign="top"))
    numeric=wb.add_format(dict(font_name=font,font_size=10,num_format="0.0000",valign="top"))
    scientific=wb.add_format(dict(font_name=font,font_size=10,num_format="0.000E+00",valign="top"))
    integer=wb.add_format(dict(font_name=font,font_size=10,num_format="0",valign="top"))
    text_fmt=wb.add_format(dict(font_name=font,font_size=10,valign="top",text_wrap=True))
    def put(name,rows):
        if not rows:return
        columns=list(dict.fromkeys(k for r in rows for k in r))
        if len(rows)>=1048576:raise ValueError(f"Excel row limit exceeded: {name}")
        ws=wb.add_worksheet(name[:31]);ws.freeze_panes(1,1);ws.set_row(0,31)
        ws.autofilter(0,0,len(rows),len(columns)-1)
        for i,k in enumerate(columns):
            ws.write(0,i,k.replace("_"," "),header)
            width=18 if len(k)<20 else 23
            if k in ("method","comparison","reference","selected","scenario_label","best_observed","branch","identity"):width=30
            if k in ("formula","implementation","experiment_settings","outputs","description","value_text","conditions","calibration_scope","sheet","selection"):width=56
            if k.endswith("seed") or k in ("root_seed","sha256"):width=24
            if k in ("parameters","true_parameters","target_parameters","fitted_parameters","coarse_parameters","branch_ranks","branch_quotient"):width=36
            ws.set_column(i,i,width)
        for j,row in enumerate(rows,1):
            wrap=False
            for i,k in enumerate(columns):
                v=row.get(k)
                if v is None:continue
                if isinstance(v,(list,tuple,dict)):
                    v=json.dumps(v,ensure_ascii=False,separators=(",",":"));wrap=True
                if isinstance(v,(bool,np.bool_)):ws.write_boolean(j,i,bool(v),normal)
                elif isinstance(v,(int,np.integer)):
                    # Excel cannot exactly represent 64-bit seed integers.
                    if abs(int(v))>=10**15:ws.write_string(j,i,str(v),normal)
                    else:ws.write_number(j,i,int(v),integer)
                elif isinstance(v,(float,np.floating)):
                    if np.isfinite(v):ws.write_number(j,i,float(v),scientific if ("_p"==k[-2:] or "error" in k or (0<abs(v)<.0001)) else numeric)
                else:
                    v=str(v)
                    ws.write_string(j,i,v[:32767],text_fmt if len(v)>55 else normal)
                    wrap |= len(v)>55
            if wrap:ws.set_row(j,30)
        ws.set_zoom(90)
    put("Run",[dict(parameter=k,value_text=json.dumps(v,ensure_ascii=False) if not isinstance(v,str) else v) for k,v in manifest.items() if k not in ("source_files","report_source_files","simulation_source_hashes","output_files")])
    put("Configuration",[dict(parameter=k,value_text=v) for k,v in asdict(protocol).items()]+[
        dict(parameter="Target false-alarm probability",value_text=PFA),
        dict(parameter="Calibration confidence scope",value_text="95% per fixed method and learning record, over its prescribed finite state grid; no simultaneous guarantee over all records or methods"),
        dict(parameter="Outer inference",value_text="Approximate t intervals across independent learning records; Holm-adjusted paired-record tests for the prespecified main comparisons"),
        dict(parameter="Conditional inference",value_text="Exact binomial intervals; Bonferroni discordance-probability interval and exact McNemar p-value"),
        dict(parameter="Wang reference",value_text="10.1016/j.dsp.2020.102757, single-primary-snapshot reductions only"),
        dict(parameter="Calibration study",value_text="Three sample-size configurations; same tolerance rule, nested samples. A is not a replay of the previous release."),
        dict(parameter="Wang_common",value_text="Reused main observations; covariance-scale form equivalent to scatter GLRT when no regularization is active."),
        dict(parameter="Frozen model",value_text="Fit and calibrate at true and supplied order 2; do not refit or recalibrate when actual order changes."),
        dict(parameter="Calibration information",value_text="Simulated true null model conditional on each learning record; not a claim of an operational unknown-model calibration procedure.")])
    put("Source hashes", [dict(stage=stage,file=k,sha256=v)
                           for stage, files in (("Simulation", manifest.get("source_files", {})),
                                                ("Report", manifest.get("report_source_files", {})))
                           for k,v in files.items()])
    put("Experiment map",[dict(zip(("experiment","description","formula_ids","experiment_settings","outputs"),x)) for x in EXPERIMENTS])
    put("Formulas",[dict(zip(("formula_id","manuscript_anchor","formula","implementation"),x)) for x in FORMULAS])
    put("Methods",[dict(method=k,category=v[0],implementation=v[1]) for k,v in METHODS.items()])
    put("Scenarios",[dict(scenario=s["index"],sweep=s["group"],value=s["value"],evaluation_jnr=s["jnr"],**s["model"]) for s in scenarios()])
    put("Figure map", [dict(experiment=e, figure=f, sheet=sheet, selection=rule,
                            formula_ids=next(x[2] for x in EXPERIMENTS if x[0]==e))
                       for e, f, sheet, rule in FIGURE_MAP])
    put("Table map", [dict(experiment=e, sheet=sheet, description=description,
                            formula_ids=next(x[2] for x in EXPERIMENTS if x[0]==e))
                       for e,sheet,description in TABLE_MAP])
    priority = ("Overall", "Main_summary", "Main", "Main_pairs", "Branch_usage",
                "Calibration_study", "Quantile_summary", "Quantile_scales", "Wang", "Wang_common", "Wang_common_pairs",
                "Order", "Frozen", "Stability", "Candidate_summary", "Candidate_stability", "Records", "Detection", "Null",
                "Pairs", "Normalizers", "Calibration", "Variants", "Frozen_config", "Search",
                "Candidates", "Wang_raw", "Algebra", "Rank_checks")
    for name in priority:
        put(name, sheets[name])
    wb.close()


FIGURE_MAP = [
    ("E01", "Fig01_Detection", "Main_summary", "Detection probability, strongest observed benchmark, known-B reference; five sweeps"),
    ("E01", "Fig02_False_Alarm", "Main_summary", "Maximum state-mean and record/state false-alarm probabilities; nominal 0.01"),
    ("E02", "Fig03_Wang", "Wang", "Known and PCA plug-in B, 1S-HE and 2S-HE; intersection dimensions 0, 1, 2"),
    ("E02", "Fig04_Wang_Common", "Wang_common", "Rank-one common model; proposed detector and four Wang tests"),
    ("E03", "Fig05_Order_Sensitivity", "Order; Frozen", "Supplied-order sweep and frozen order-2 model"),
]

TABLE_MAP = [
    ("E01", "Overall; Main_summary; Main_pairs; Branch_usage", "Main performance and fixed-core comparison"),
    ("E01", "Calibration_study; Quantile_summary", "A/B/C calibration budgets and median relative quantile interval width"),
    ("E02", "Wang; Wang_common; Wang_common_pairs; Algebra; Rank_checks", "Known-B, plug-in and algebraic checks"),
    ("E03", "Order; Frozen", "Order sensitivity and frozen calibration"),
    ("E04", "Stability; Candidate_summary", "Equal-budget search and candidate-set stability"),
]


def save(fig, dest, name, dpi):
    fig.savefig(dest / (name + ".png"), dpi=dpi)
    fig.savefig(dest / (name + ".pdf"))
    plt.close(fig)


def group_axes():
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.65), layout="constrained")
    axes = axes.ravel()
    axes[-1].axis("off")
    return fig, axes


def panel_rows(rows, group_name):
    return sorted([r for r in rows if r.get("sweep") == group_name], key=lambda r: r["value"])


def label_group(g):
    return {"JNR":"JNR (dB)", "K":"Secondary snapshots", "J":"Nuisance order",
            "Separation":"Parameter separation", "Mismatch":"Phase mismatch (rad)"}[g]


def main_figures(sheets, dest, dpi):
    rows = sheets["Main_summary"]
    fig, axs = group_axes()
    for ax, g in zip(axs, GROUPS):
        rr = panel_rows(rows, g)
        if not rr:
            ax.axis("off")
            continue
        x = [r["value"] for r in rr]
        ax.plot(x, [r["mean_pd"] for r in rr], "o-", c=BLUE, lw=1.5, ms=4)
        if all(r["pd_low"] is not None for r in rr):
            ax.fill_between(x, [r["pd_low"] for r in rr], [r["pd_high"] for r in rr],
                            color=BLUE, alpha=.14, lw=0)
        ax.plot(x, [r["comparison_pd"] for r in rr], "s--", c=ORANGE, lw=1.15, ms=3.5)
        ax.plot(x, [r["reference_pd"] for r in rr], "^:", c=TEAL, lw=1.2, ms=4)
        ax.set(xticks=x, xticklabels=[f"{r['value']:g}" for r in rr], xlabel=label_group(g),
               ylim=(0, 1), ylabel="Detection probability")
        if g == "Separation":
            ax.tick_params(axis="x", labelrotation=30)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
        ax.grid(axis="y")
    axs[-1].legend(handles=[Line2D([], [], c=BLUE, marker="o", label=PROPOSED),
        Line2D([], [], c=ORANGE, ls="--", marker="s", label="Best observed benchmark"),
        Line2D([], [], c=TEAL, ls=":", marker="^", label="Known-B reference")],
        loc="center", frameon=False)
    save(fig, dest, "Fig01_Detection", dpi)

    fig, axs = group_axes()
    for ax, g in zip(axs, GROUPS):
        rr = panel_rows(rows, g)
        if not rr:
            ax.axis("off")
            continue
        x = [r["value"] for r in rr]
        ax.plot(x, [r["max_mean_state_pfa"] for r in rr], "o-", c=BLUE, lw=1.3, ms=4)
        ax.plot(x, [r["max_record_state_pfa"] for r in rr], "s--", c=ORANGE, lw=1., ms=3)
        ax.axhline(PFA, ls=":", c=GRAY, lw=1)
        ax.set(xticks=x, xticklabels=[f"{r['value']:g}" for r in rr], xlabel=label_group(g),
               ylabel="False-alarm probability")
        if g == "Separation":
            ax.tick_params(axis="x", labelrotation=30)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
        ax.grid(axis="y")
    axs[-1].legend(handles=[Line2D([], [], c=BLUE, marker="o", label="Maximum state mean"),
        Line2D([], [], c=ORANGE, ls="--", marker="s", label="Maximum record/state"),
        Line2D([], [], c=GRAY, ls=":", label="Nominal 0.01")], loc="center", frameon=False)
    save(fig, dest, "Fig02_False_Alarm", dpi)


def wang_figures(sheets, dest, dpi):
    rows = sheets["Wang"]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.8), layout="constrained", sharey=True)
    for d, ax in enumerate(axs):
        rr = [r for r in rows if r["intersection"] == d]
        for basis, c in (("Known B", BLUE), ("PCA plug-in B", TEAL)):
            for method, ls, marker in (("Wang 1S-HE", "-", "o"), ("Wang 2S-HE", "--", "s")):
                a = sorted([r for r in rr if r["basis"] == basis and r["method"] == method], key=lambda r: r["snr"])
                ax.plot([r["snr"] for r in a], [r["mean_pd"] for r in a],
                        ls=ls, marker=marker, ms=3.5, lw=1.2, color=c)
        ax.set(title=f"Intersection dimension {d}", xlabel="Target power (dB)", ylim=(0,1))
        ax.grid(axis="y")
    axs[0].set_ylabel("Detection probability")
    fig.legend(handles=[Line2D([],[],c=BLUE,label="Known B"), Line2D([],[],c=TEAL,label="PCA plug-in B"),
                        Line2D([],[],c=GRAY,marker="o",label="1S-HE"),
                        Line2D([],[],c=GRAY,marker="s",ls="--",label="2S-HE")],
               loc="outside upper center", ncol=4, frameon=False)
    save(fig, dest, "Fig03_Wang", dpi)

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
    styles = [(PROPOSED, BLUE, "-", "o", PROPOSED),
              (WANG_METHODS[0], ORANGE, "-", "s", "Known B: 1S-HE"),
              (WANG_METHODS[1], ORANGE, "--", "^", "Known B: 2S-HE"),
              (WANG_METHODS[2], TEAL, "-", "D", "PCA plug-in: 1S-HE"),
              (WANG_METHODS[3], TEAL, "--", "v", "PCA plug-in: 2S-HE")]
    for name, c, ls, marker, label in styles:
        rr = sorted([r for r in sheets["Wang_common"] if r["method"] == name], key=lambda r: r["value"])
        x = [r["value"] for r in rr]; labels = [f"{r['value']:g}" for r in rr]
        for ax, metric in zip(axs, ("mean_pd", "max_record_state_pfa")):
            ax.plot(x, [r[metric] for r in rr], ls=ls, marker=marker, c=c, ms=4,
                    lw=1.15, label=label)
            ax.set(xticks=x, xticklabels=labels, xlabel="Parameter separation")
            ax.grid(axis="y")
    axs[0].set(ylabel="Detection probability", ylim=(0,1))
    axs[1].set(ylabel="Maximum false-alarm rate")
    axs[1].axhline(PFA, c=GRAY, ls=":")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False)
    save(fig, dest, "Fig04_Wang_Common", dpi)


def order_figure(sheets, dest, dpi):
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.6), layout="constrained")
    methods = (PROPOSED, "PCA-NS-QS", "Grid-QS", "Oracle-QS")
    marks = ("o", "s", "^", "D")
    for col in range(3):
        if col < 2:
            j = (2,4)[col]
            rows = [r for r in sheets["Order"] if r["true_order"] == j]
            field, title, xlabel = "assumed_order", f"True order {j}", "Supplied order"
        else:
            rows = sheets["Frozen"]
            field, title, xlabel = "test_true_order", "Frozen at order 2", "Actual test order"
        axs[0,col].set_title(title)
        for i,name in enumerate(methods):
            rr = sorted([r for r in rows if r["method"] == name], key=lambda r:r[field])
            if not rr: continue
            x = [r[field] for r in rr]
            for ax, metric in ((axs[0,col],"mean_pd"),(axs[1,col],"max_record_state_pfa")):
                ax.plot(x,[r[metric] for r in rr], marker=marks[i], c=PALETTE[i],
                        ls="-" if i==0 else "--", lw=1.2, ms=3.7)
                ax.set(xticks=sorted(set(x)), xlabel=xlabel)
                ax.grid(axis="y")
        axs[0,col].set_ylim(0,1)
        axs[1,col].axhline(PFA,c=GRAY,ls=":",lw=.9)
    axs[0,0].set_ylabel("Detection probability")
    axs[1,0].set_ylabel("Maximum false-alarm rate")
    fig.legend(handles=[Line2D([],[],c=PALETTE[i],marker=marks[i],ls="-" if i==0 else "--",
                              label=n if i!=3 else "Known-B reference") for i,n in enumerate(methods)],
               loc="outside upper center", ncol=4, frameon=False)
    save(fig,dest,"Fig05_Order_Sensitivity",dpi)


def export(records, output, manifest, protocol, strict_font=True):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest["figure_style"] = configure_font(strict_font)
    dpi = 600 if strict_font else 180
    sheets = summaries(records)
    write_workbook(output / "Experiments.xlsx", sheets, manifest, protocol)
    main_figures(sheets,output,dpi)
    wang_figures(sheets,output,dpi)
    order_figure(sheets,output,dpi)
    return sheets
