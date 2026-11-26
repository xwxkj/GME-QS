"""Run the complete numerical evaluation and export its tables and figures."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
import platform
from pathlib import Path
import re
import sqlite3
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections import Counter
from dataclasses import asdict
import venv
import zlib
import zipfile

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "results"
sys.path.insert(0, str(CODE))
sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

MINIMUM = {"numpy": (2, 2), "scipy": (1, 16), "matplotlib": (3, 10), "XlsxWriter": (3, 2)}


def ready():
    for name, version in MINIMUM.items():
        try:
            v = metadata.version(name)
            current=tuple(map(int, re.findall(r"\d+", v)[:2]))
            if current < version or current[0]>version[0]:
                return False
        except metadata.PackageNotFoundError:
            return False
    return True


def bootstrap():
    """Use the selected interpreter or an existing project environment."""
    if sys.version_info < (3, 12) or struct.calcsize("P") != 8:
        raise RuntimeError("Select a 64-bit Python 3.12 or newer interpreter in the IDE.")

    environment = ROOT / ".venv"
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    in_project_env = Path(sys.prefix).resolve() == environment.resolve()
    restarted = os.environ.get("ME_SAGE_QS_ENV_RESTARTED") == "1"

    if restarted:
        if not ready():
            raise RuntimeError("The project environment does not satisfy requirements.txt.")
        return
    if ready() and (in_project_env or not executable.exists()):
        return

    if not executable.exists():
        print("Creating the project Python environment ...", flush=True)
        venv.EnvBuilder(with_pip=True).create(environment)

    # Use argument lists throughout; no shell quoting or platform-specific launcher.
    probe = (
        "import sys, struct, re, importlib.metadata as m; "
        f"minimum = {MINIMUM!r}; "
        "assert sys.version_info >= (3, 12) and struct.calcsize('P') == 8; "
        "versions = {k: tuple(map(int, re.findall(r'\\d+', m.version(k))[:2])) "
        "for k in minimum}; "
        "assert all(minimum[k] <= versions[k] and versions[k][0] == minimum[k][0] "
        "for k in minimum)"
    )
    check = subprocess.run(
        [str(executable), "-c", probe], cwd=ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if check.returncode != 0:
        if ready():
            return
        print("Installing project dependencies ...", flush=True)
        try:
            subprocess.check_call(
                [str(executable), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                cwd=ROOT,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Dependency installation failed. Check internet access and the Python environment, then run main.py again.") from exc
    child_env = dict(os.environ, ME_SAGE_QS_ENV_RESTARTED="1")
    raise SystemExit(subprocess.call(
        [str(executable), str(ROOT / "main.py"), *sys.argv[1:]],
        cwd=ROOT, env=child_env,
    ))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def source_hashes():
    paths=[ROOT/"main.py",ROOT/"requirements.txt",*sorted(CODE.glob("*.py"))]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}


def simulation_source_hashes():
    paths = [ROOT / "requirements.txt", *sorted(CODE.glob("*.py"))]
    hashes = {}
    for p in paths:
        if p.name == "report.py":
            continue
        raw = p.read_bytes()
        if p.name == "settings.py":
            raw = raw.split(b"\nEXPERIMENTS = [", 1)[0]
        hashes[p.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return hashes


def local_environment():
    return dict(system=platform.system(), machine=platform.machine(),
                os_release=platform.release(), python=platform.python_version(),
                dependencies={k: metadata.version(k) for k in MINIMUM}, blas_threads=1)


def load_records(folder, manifest, protocol, jobs):
    """Check recorded trials without resampling or changing their provenance."""
    if manifest.get("simulation_source_hashes") != simulation_source_hashes():
        raise RuntimeError("The numerical source or simulation settings have changed.")
    path = folder / "records.json.gz"
    if sha(path) != manifest["output_files"][path.name]:
        raise RuntimeError("Numerical record hash mismatch.")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    if (payload["identity"] != manifest["identity"] or
            payload["protocol"] != asdict(protocol) or
            manifest["protocol"] != asdict(protocol)):
        raise RuntimeError("Recorded identity or protocol mismatch.")
    identity = hashlib.sha256(encode(dict(
        version=manifest["version"], protocol=manifest["protocol"], jobs=jobs,
        source_files=manifest["source_files"], environment=manifest["environment"],
        check=False))).hexdigest()
    if identity != manifest["identity"]:
        raise RuntimeError("Original simulation identity mismatch.")
    records = payload["records"]
    if len(records) != len(jobs) or manifest["completed_jobs"] != len(jobs):
        raise RuntimeError("The numerical evaluation is incomplete.")
    expected = {j["id"]: j for j in jobs}
    actual = {r["job"]["id"]: r for r in records}
    if len(actual) != len(records) or set(actual) != set(expected):
        raise RuntimeError("Recorded task list differs from the configured experiments.")
    ordered = [actual[j["id"]] for j in jobs]
    for r, j in zip(ordered, jobs):
        validate_record(r, j)
    if crosscheck(ordered) != manifest["validation"]:
        raise RuntimeError("Recorded numerical consistency checks do not match.")
    return ordered


def encode(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")


def worker(job,protocol,check):
    from experiments import execute
    result=execute(job,protocol,check)
    validate_record(result,job)
    return result


def validate_record(record,job):
    if record["job"] != job:
        raise AssertionError("Job identity mismatch")
    for key in ("detection","null"):
        for r in record.get(key,[]):
            if r["trials"]<=0 or not 0<=r["hits"]<=r["trials"]:
                raise AssertionError("Invalid hit count")
            estimate=r["pd" if key=="detection" else "pfa"]
            if abs(estimate-r["hits"]/r["trials"])>1e-12:
                raise AssertionError("Hit count does not match estimate")
    det={(r.get("test_true_order"),r["method"]):r["hits"] for r in record.get("detection",[])}
    for r in record.get("pairs",[]):
        a,b,c,d=(r[k] for k in ("n00","n01","n10","n11"))
        if min(a,b,c,d)<0 or a+b+c+d!=r["trials"]:
            raise AssertionError("Invalid paired counts")
        if c+d!=det[(r.get("test_true_order"),r["reference"])] or b+d!=det[(r.get("test_true_order"),r["comparison"])]:
            raise AssertionError("Paired counts do not recover detection marginals")
    encode(record)


def crosscheck(records):
    from settings import PROPOSED, CORE_CONTROL, JNR_GRID
    order_data = {}
    frozen_matches = 0
    fusion_matches = 0
    calibration_matches = 0
    search_checks = 0
    rank_checks = 0
    identity_rows = []
    for r in records:
        job = r["job"]
        identity_rows.extend(r.get("algebra", []))
        identity_rows.extend(r.get("identities", []))
        rank_checks += len(r.get("algebra_checks", []))
        if job["experiment"] == "E03":
            key = r["true_order"], job["record"]
            digest = r["learning_sha256"]
            if key in order_data and order_data[key] != digest:
                raise AssertionError("Order sweep changed the physical learning data")
            order_data[key] = digest
            if r.get("frozen_tests"):
                for field in ("detection", "null", "pairs"):
                    nominal = [x for x in r[field] if "test_true_order" not in x]
                    repeated = [{k: v for k, v in x.items() if k != "test_true_order"}
                                for x in r[field] if x.get("test_true_order") == 2]
                    if not repeated or any(x not in nominal for x in repeated):
                        raise AssertionError("Frozen nominal record does not match original counts")
                frozen_matches += 1
        elif job["experiment"] == "E01":
            if r["detector"]["selected"] == "Core fusion":
                for field in ("detection", "null"):
                    a = [{k:v for k,v in x.items() if k!="method"}
                         for x in r[field] if x["method"] == PROPOSED]
                    b = [{k:v for k,v in x.items() if k!="method"}
                         for x in r[field] if x["method"] == CORE_CONTROL]
                    if a != b:
                        raise AssertionError("Selected and fixed core counts differ")
                fusion_matches += 1
            if r.get("variants"):
                if len(r["variants"]) != 6:
                    raise AssertionError("Three calibration configurations are required")
                if r["detector"]["selected"] != "Core fusion":
                    for field in ("detection", "null"):
                        a = [{k:v for k,v in x.items() if k!="method"}
                             for x in r[field] if x["method"] == PROPOSED]
                        b = [{k:v for k,v in x.items() if k!="method"}
                             for x in r[field] if x["method"] == "Selected | B"]
                        if a != b:
                            raise AssertionError("Normalization altered a non-fusion alternative")
                    calibration_matches += 1
        elif job["experiment"] == "E04":
            if len(r["search"]) != 3 or len({x["evaluations"] for x in r["search"]}) != 1:
                raise AssertionError("Unequal solver objective budgets")
            stages = ("retained_initial_population", "generation_1", "generation_2")
            minima = [min(x["protected_objective"] for x in r["candidates"] if x["stage"]==stage)
                      for stage in stages]
            if any(b > a + 1e-10 for a,b in zip(minima,minima[1:])):
                raise AssertionError("Elite objective increased")
            search_checks += 1
        for row in r.get("wang", []):
            for hits, trials, rate in (("hits", "trials", "pd"),
                                      ("null_hits", "null_trials", "pfa")):
                if not 0 <= row[hits] <= row[trials] or row[trials] <= 0:
                    raise AssertionError("Invalid Wang counts")
                if abs(row[hits]/row[trials]-row[rate]) > 1e-12:
                    raise AssertionError("Inconsistent Wang probability")
    disagreements = sum(x["decision_disagreements"] for x in identity_rows)
    max_error = max((x["max_absolute_error"] for x in identity_rows), default=0.)
    if disagreements or max_error > 1e-8:
        raise AssertionError(f"Fixed-space identity failed: {disagreements} decisions, error {max_error}")
    return dict(order_data_groups=len(order_data), frozen_nominal_matches=frozen_matches,
                selected_core_matches=fusion_matches,
                nonfusion_calibration_matches=calibration_matches,
                equal_budget_search_records=search_checks,
                wang_identity_cases=len(identity_rows),
                wang_identity_decision_disagreements=disagreements,
                wang_max_absolute_error=max_error, wang_rank_and_scale_checks=rank_checks)


class Checkpoint:
    def __init__(self,path,identity,manifest):
        self.db=sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, data BLOB NOT NULL, digest TEXT NOT NULL)")
        row=self.db.execute("SELECT value FROM metadata WHERE name='identity'").fetchone()
        if row is None:
            self.db.executemany("INSERT INTO metadata VALUES (?,?)",[("identity",identity),("run",json.dumps(manifest))]);self.db.commit()
        elif row[0]!=identity:
            self.db.close()
            raise RuntimeError("The incomplete run used different source, settings, or dependencies. Move .run_state.sqlite and any existing results to a separate folder before starting a new run.")
        self.manifest=json.loads(self.db.execute("SELECT value FROM metadata WHERE name='run'").fetchone()[0])

    def completed(self):return {x[0] for x in self.db.execute("SELECT id FROM records")}

    def put(self,result):
        raw=encode(result)
        self.db.execute("INSERT INTO records VALUES (?,?,?)",(result["job"]["id"],zlib.compress(raw,6),hashlib.sha256(raw).hexdigest()))
        self.db.commit()

    def collect(self,jobs):
        expected={j["id"]:j for j in jobs}
        records=[]
        for i,data,digest in self.db.execute("SELECT id,data,digest FROM records ORDER BY id"):
            if i not in expected:raise AssertionError("Unexpected checkpoint record")
            raw=zlib.decompress(data)
            if hashlib.sha256(raw).hexdigest()!=digest:raise AssertionError("Checkpoint data damaged")
            r=json.loads(raw);validate_record(r,expected[i]);records.append(r)
        if len(records)!=len(jobs):raise AssertionError("Incomplete experiment set")
        return records

    def close(self):self.db.close()


def run_jobs(jobs,protocol,check,checkpoint,workers):
    done=checkpoint.completed()
    expected={j["id"] for j in jobs}
    if not done<=expected:raise RuntimeError("Checkpoint contains unexpected tasks")
    pending=iter([j for j in jobs if j["id"] not in done]);total=len(jobs);n=len(done)
    print(f"Completed: {n}/{total}. Workers: {workers}.",flush=True)
    if workers==1:
        for j in pending:
            checkpoint.put(worker(j,protocol,check));n+=1
            print(f"[{n}/{total}] {j['id']} completed",flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        running={}
        for _ in range(workers):
            job=next(pending,None)
            if job is not None:running[pool.submit(worker,job,protocol,check)]=job
        while running:
            finished,_=wait(running,return_when=FIRST_COMPLETED)
            for future in finished:
                j=running.pop(future)
                try:r=future.result()
                except Exception as exc:raise RuntimeError(f"Experiment {j['id']} failed: {j}") from exc
                checkpoint.put(r);n+=1
                print(f"[{n}/{total}] {j['id']} completed",flush=True)
                job=next(pending,None)
                if job is not None:running[pool.submit(worker,job,protocol,check)]=job


def verify_output(folder,identity=None):
    p=folder/"manifest.json"
    if not p.exists():return False
    data=json.loads(p.read_text(encoding="utf-8"))
    if data.get("status") != "complete":
        raise RuntimeError("Run main.py to complete the result export.")
    if identity is not None and data.get("identity")!=identity:
        raise RuntimeError("Existing results belong to a different run. Archive the results folder before starting a new run.")
    if data.get("report_source_files") != source_hashes():
        raise RuntimeError("The report source has changed since export.")
    if data.get("simulation_source_hashes") != simulation_source_hashes():
        raise RuntimeError("The simulation source has changed since the recorded run.")
    expected=data["output_files"]
    actual={p.name for p in folder.iterdir() if p.name not in ("manifest.json", ".DS_Store")}
    if actual!=set(expected):raise RuntimeError("Result file list differs from the manifest")
    for name,digest in expected.items():
        if sha(folder/name)!=digest:raise RuntimeError(f"Changed result file: {name}")
    return True


def finish(records, protocol, manifest, output, check=False, recorded_file=None):
    from report import export
    validation = crosscheck(records)
    if recorded_file is None:
        manifest["validation"] = validation
        manifest["completed_utc"] = now()
        manifest["completed_jobs"] = len(records)
        manifest["simulation_source_hashes"] = simulation_source_hashes()
    elif validation != manifest["validation"]:
        raise RuntimeError("Recorded validation differs from the original run.")
    manifest["status"] = "check" if check else "complete"
    manifest["report_source_files"] = source_hashes()
    manifest["report_environment"] = local_environment()
    manifest["report_generated_utc"] = now()
    manifest["report_edition"] = "five figures"
    manifest["eligible_for_manuscript_review"] = (
        not check and manifest["environment"]["system"] == "Darwin"
        and platform.system() == "Darwin")
    with tempfile.TemporaryDirectory(prefix="gme_qs_export_", dir=ROOT) as tmp:
        stage = Path(tmp)
        print("Generating Excel tables and five figures ...", flush=True)
        export(records, stage, manifest, protocol, strict_font=not check)
        if recorded_file is None:
            with gzip.open(stage / "records.json.gz", "wb", compresslevel=6) as f:
                f.write(encode({"identity": manifest["identity"],
                                "protocol": asdict(protocol), "records": records}))
        else:
            shutil.copyfile(recorded_file, stage / "records.json.gz")
            if sha(stage / "records.json.gz") != manifest["output_files"]["records.json.gz"]:
                raise RuntimeError("The original numerical record was changed.")
        manifest["output_files"] = {p.name: sha(p) for p in sorted(stage.iterdir()) if p.is_file()}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for p in sorted(stage.iterdir()):
            if p.name != "manifest.json":
                os.replace(p, output / p.name)
        os.replace(stage / "manifest.json", output / "manifest.json")


def pack_results():
    """Archive verified output files, leaving the result directory unchanged."""
    if not verify_output(RESULTS):
        raise RuntimeError("No completed result manifest found")
    data = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    name = ("ME_SAGE_QS_Mac_Results_5Figures.zip" if data["eligible_for_manuscript_review"]
            else "ME_SAGE_QS_Local_Results_5Figures.zip")
    archive = ROOT.parent / name
    # Write atomically, so an interruption cannot leave a partial transfer archive.
    with tempfile.TemporaryDirectory(prefix="gme_qs_archive_", dir=ROOT.parent) as tmp:
        staged = Path(tmp) / name
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as z:
            for file in sorted(["manifest.json", *data["output_files"]]):
                z.write(RESULTS / file, "results/" + file)
        with zipfile.ZipFile(staged) as z:
            if z.testzip() is not None:
                raise RuntimeError("The result archive failed its integrity check")
            for file, digest in data["output_files"].items():
                if hashlib.sha256(z.read("results/" + file)).hexdigest() != digest:
                    raise RuntimeError(f"Archive hash mismatch: {file}")
        verify_output(RESULTS)
        os.replace(staged, archive)
    print("Result integrity: PASS", flush=True)
    print("Result archive:", archive, flush=True)
    if not data["eligible_for_manuscript_review"]:
        print("This run is not designated as the manuscript's Mac result.", flush=True)
    return archive


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Run small functional tests without writing formal results.")
    parser.add_argument("--workers",type=int,default=min(4,os.cpu_count() or 1))
    parser.add_argument("--verify",action="store_true",help="Verify the completed output file hashes without simulation.")
    parser.add_argument("--pack-results",action="store_true",help="Archive the verified result files for transfer.")
    args=parser.parse_args()
    if args.verify or args.pack_results:
        if not verify_output(RESULTS):
            raise RuntimeError("No completed result manifest found")
        data = json.loads((RESULTS/"manifest.json").read_text(encoding="utf-8"))
        print("Result integrity: PASS")
        print("Recorded platform:", data["environment"]["system"])
        print("Completed tasks:", data["completed_jobs"])
        if args.pack_results:
            pack_results()
        return
    if args.workers<1:parser.error("--workers must be at least 1")
    bootstrap()
    print(f"ME-SAGE-QS | {platform.system()} | Python {platform.python_version()}", flush=True)
    print("Project:", ROOT, flush=True)
    from settings import FORMAL,CHECK,VERSION
    from experiments import jobs as make_jobs
    from report import configure_font
    protocol=CHECK if args.check else FORMAL
    protocol.validate()
    if not args.check and platform.system() not in ("Darwin","Windows"):
        raise RuntimeError("The paper run is reserved for macOS or Windows. Use --check for a functional test on this system. Only Mac results will be used in the manuscript.")
    font=configure_font(strict=not args.check)
    jobs=make_jobs(protocol,args.check)
    sources=source_hashes()
    environment=local_environment()
    identity=hashlib.sha256(encode(dict(version=VERSION,protocol=asdict(protocol),jobs=jobs,
                                      source_files=sources,environment=environment,check=args.check))).hexdigest()
    manifest=dict(identity=identity,version=VERSION,protocol=asdict(protocol),environment=environment,
                  source_files=sources,started_utc=now(),experiment_counts=dict(Counter(j["experiment"] for j in jobs)),
                  figure_style=font,run_mode="functional check" if args.check else "local complete evaluation",
                  primary_observation_model="synthetic complex vector observations",
                  random_streams="PCG64; SeedSequence(root, scene, record, stage, coordinates); fixed batch size",
                  inference_scope="Conditional finite-grid calibration; outer-record intervals are approximate.")
    if args.check:
        with tempfile.TemporaryDirectory(prefix="gme_qs_check_") as tmp:
            p=Path(tmp);cp=Checkpoint(p/"state.sqlite",identity,manifest)
            try:
                run_jobs(jobs,protocol,True,cp,min(args.workers,len(jobs)))
                records=cp.collect(jobs)
                finish(records,protocol,cp.manifest,p/"output",True)
                if cp.manifest["validation"]["wang_identity_decision_disagreements"]:
                    raise AssertionError("Wang identity check failed")
                print("Functional check: PASS. No formal results have been written.",flush=True)
            finally:cp.close()
        return
    existing = RESULTS / "manifest.json"
    if existing.exists():
        recorded = json.loads(existing.read_text(encoding="utf-8"))
        if recorded.get("status") == "report_pending":
            print("Using the recorded Mac evaluation. No Monte Carlo tasks will be repeated.", flush=True)
            records = load_records(RESULTS, recorded, protocol, jobs)
            finish(records, protocol, recorded, RESULTS, recorded_file=RESULTS / "records.json.gz")
        if verify_output(RESULTS):
            print("All result files verified.", flush=True)
            pack_results()
            return
    state=ROOT/".run_state.sqlite"
    if RESULTS.exists() and any(RESULTS.iterdir()) and not state.exists():
        raise RuntimeError("Results is not empty and no matching checkpoint exists. Archive the folder first.")
    cp=Checkpoint(state,identity,manifest)
    print("Experiment tasks:",manifest["experiment_counts"],flush=True)
    try:
        run_jobs(jobs,protocol,False,cp,args.workers)
        records=cp.collect(jobs)
        if source_hashes()!=sources:raise RuntimeError("Source changed during the run")
        finish(records,protocol,cp.manifest,RESULTS,False)
        verify_output(RESULTS,identity)
    finally:cp.close()
    state.unlink(missing_ok=True)
    print("Complete. Excel tables, figures, raw records and manifest:",RESULTS,flush=True)
    pack_results()
    print("All output hashes verified. Review the Mac run before publication.", flush=True)


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()
