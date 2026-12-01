"""Run additional evaluation seeds of the benchmark on a local machine.

Every job uses exactly the settings, hyperparameters and budgets of the
campaign in experiments/orchestrate.py. Only the seeds are new. A setting
gets the methods of the campaign plus the earlier FedTorus versions that the
report compares against (FedTorus-noSelect, FedTorus-noMom, FedTorus-G),
so every table keeps the same seeds for every method.

By default the 12- and 16-qubit scaling study gets seeds 3 to 9 and every
other group gets seeds 5 to 9, so that every setting ends with ten seeds.
The development seeds (1000 and above) are never touched.

Usage, from the code/ folder of the project:

    pip install -r requirements.txt
    python experiments/run_more_seeds.py --dry-run           # jobs and a rough time estimate
    caffeinate -i python experiments/run_more_seeds.py      # run (macOS: caffeinate keeps it awake)
    python experiments/run_more_seeds.py --status            # progress, also while it runs
    python experiments/run_more_seeds.py --merge --rebuild   # add the records, rebuild the paper tables and figures

Ctrl-C stops every job. Running the same command again resumes. Finished
runs are skipped and an interrupted run continues from its last completed
round (per-round checkpoints). Restrict the work with --groups, --seeds,
--datasets, --qubits and --methods, for example

    python experiments/run_more_seeds.py --groups scaling --qubits 16 --seeds 3-5 --workers 4

New records go to results/raw/more/<group>/, one file per job, with logs in
results/raw/more/logs/. The files read by the tables, results/raw/<group>.jsonl,
change only when --merge appends the new records to them (a backup of each
file is written first).
"""
import argparse
import datetime as dt
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = CODE   # repository root
sys.path.insert(0, HERE)
from orchestrate import COMMON, HP, SCALING_HP, jobs  # noqa: E402

GROUPS = ["scaling", "main", "noise", "shots", "wrap", "ablation"]
DEFAULT_SEEDS = {"scaling": list(range(3, 10))}
DEFAULT_OTHER = list(range(5, 10))
VERSIONS = ("FedTorus-noSelect", "FedTorus-noMom", "FedTorus-G")   # earlier versions kept as comparisons
XLA_OPTIONS = ["--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
               "--xla_cpu_multi_thread_eigen=false", ""]


# --------------------------------------------------------------------------- helpers
def parse_seeds(tokens):
    out = []
    for tok in tokens or []:
        for part in str(tok).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out += list(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
    return list(dict.fromkeys(out))


def group_hp(group):
    """Hyperparameters exactly as in the campaign. The scaling study offers
    only s = 1 and s = inf to calibration, for every FedTorus version."""
    if group != "scaling":
        return HP
    hp = {k: dict(v) for k, v in SCALING_HP.items()}
    for m in VERSIONS:
        hp[m] = dict(HP[m])
        hp[m]["scales"] = [1.0]
    return hp


def is_current(r):
    """Old FedTorus versions were stored under the name FedTorus before they
    were renamed. A FedTorus record counts only if it is the final version."""
    return r.get("method") != "FedTorus" or r.get("hp", {}).get("server_mom") == 0.5


def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:      # a line cut off by a crash
                continue
    return out


def group_files(raw_dir, out_dir, group):
    files = [os.path.join(raw_dir, f"{group}.jsonl")]
    gdir = os.path.join(out_dir, group)
    for sub in (gdir, os.path.join(gdir, "merged")):
        if os.path.isdir(sub):
            files += [os.path.join(sub, f) for f in sorted(os.listdir(sub)) if ".jsonl" in f]
    return files


def rkey(r):
    return (r["dataset"], int(r["d"]), int(r["qubits"]), float(r["alpha"]), r["method"], int(r["seed"]))


def scan(raw_dir, out_dir, groups):
    """Runs that already exist, methods present per setting and run times."""
    have, present, secs = set(), defaultdict(set), defaultdict(list)
    for g in groups:
        for f in group_files(raw_dir, out_dir, g):
            for r in read_jsonl(f):
                if not is_current(r):
                    continue
                k = rkey(r)
                have.add((g,) + k)
                if f.endswith(f"{g}.jsonl") and os.path.dirname(f) == raw_dir:
                    present[(g,) + k[:4]].add(r["method"])
                if r.get("seconds"):
                    secs[(g, k[2], k[4])].append(float(r["seconds"]))
    return have, present, secs


def estimator(secs):
    by_qm, by_q = defaultdict(list), defaultdict(list)
    for (g, q, m), v in secs.items():
        by_qm[(q, m)] += v
        by_q[q] += v

    def est(g, q, m):
        for table, key in ((secs, (g, q, m)), (by_qm, (q, m)), (by_q, q)):
            if table.get(key):
                return statistics.median(table[key])
        return 600.0 if q >= 16 else 120.0
    return est


def fmt_h(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def alpha_tag(a):
    return "iid" if a == "inf" else a


# --------------------------------------------------------------------------- the plan
def plan(args):
    groups = args.groups
    have, present, secs = scan(args.raw_dir, args.out_dir, groups)
    est = estimator(secs)
    cfgs = defaultdict(list)
    for g, ds, d, n, a, m, extra in jobs():
        cfgs[(g, ds, d, n, a, tuple(extra))].append(m)
    todo, target = [], 0
    for (g, ds, d, n, a, extra), meths in sorted(cfgs.items(), key=lambda kv: (GROUPS.index(kv[0][0]), kv[0][1:5])):
        if g not in groups or (args.datasets and ds not in args.datasets) or (args.qubits and n not in args.qubits):
            continue
        ck = (g, ds, int(d), int(n), float(a))
        extra_versions = [] if args.skip_versions else sorted(m for m in present.get(ck, ()) if m in VERSIONS)
        meths = list(dict.fromkeys(meths + extra_versions))
        if args.methods:
            meths = [m for m in meths if m in args.methods]
        if not meths:
            continue
        seeds = args.seeds or DEFAULT_SEEDS.get(g, DEFAULT_OTHER)
        target += len(meths) * len(seeds)
        missing = {s: [m for m in meths if (g, ds, int(d), int(n), float(a), m, s) not in have] for s in seeds}
        missing = {s: ms for s, ms in missing.items() if ms}
        # one process per setting at 4 qubits (seconds per run), per seed at 8 and 12 qubits and
        # per seed and method at 16 qubits (about ten minutes per run)
        bundles = defaultdict(list)
        for s, ms in missing.items():
            if int(n) <= 4:
                bundles[tuple(ms)].append(s)
            elif int(n) < 16:
                bundles[(tuple(ms), s)].append(s)
            else:
                for m in ms:
                    bundles[((m,), s)].append(s)
        for key, ss in bundles.items():
            ms = list(key if int(n) <= 4 else key[0])
            sname = f"s{ss[0]}" if len(ss) == 1 else f"s{ss[0]}-{ss[-1]}" if ss == list(range(ss[0], ss[-1] + 1)) \
                else "s" + "_".join(map(str, ss))
            name = f"{g}_{ds}-{d}D_{n}q_a{alpha_tag(a)}_{sname}" + (f"_{ms[0]}" if int(n) >= 16 else "")
            todo.append({"group": g, "ds": ds, "d": d, "n": int(n), "a": a, "extra": list(extra), "seeds": ss,
                         "methods": ms, "name": name, "heavy": int(n) >= 16, "runs": len(ms) * len(ss),
                         "est": sum(est(g, int(n), m) for m in ms) * len(ss)})
    return todo, target


def command(job, args):
    out = os.path.join(args.out_dir, job["group"], job["name"] + ".jsonl")
    cmd = [sys.executable, os.path.join(HERE, "run_benchmark.py"), "--dataset", job["ds"], "--d", str(job["d"]),
           "--qubits", str(job["n"]), "--alpha", job["a"], "--methods", *job["methods"],
           "--seeds", *map(str, job["seeds"]), "--hp", json.dumps(group_hp(job["group"])), "--tag", job["group"],
           "--out", out] + COMMON + job["extra"]
    if not args.no_ckpt:
        cmd.append("--ckpt")
    return cmd, out


# --------------------------------------------------------------------------- environment
def child_env(xla, cache_dir):
    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    if xla:
        env["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + xla).strip()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    env["JAX_COMPILATION_CACHE_DIR"] = cache_dir
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def cpu_flags():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return None


def environment_advice(err):
    """Turn the most common installation failures into a concrete fix."""
    msg = ["The environment check failed."]
    flags = cpu_flags()
    if "No module named" in err:
        msg += ["A package is missing. Install the requirements with", "    pip install -r requirements.txt"]
    elif "AVX2" in err:
        msg += ["This CPU has AVX but not AVX2. JAX 0.12 and later need AVX2 (Intel Haswell, 2013, or newer).",
                "JAX 0.11.2 is the last release without that requirement, and the project runs on it:",
                '    pip install --user "jax[cpu]>=0.4.30,<0.12"']
    elif "AVX" in err:
        msg += ["This CPU does not support AVX, which every released jaxlib needs.",
                "Run on a newer machine (on a cluster, a compute node is often newer than the login node),",
                "or build jaxlib from source for this CPU."]
    else:
        msg += ["Install the requirements with", "    pip install -r requirements.txt", "and run again."]
    if flags is not None:
        msg += [f"CPU flags: avx {'yes' if 'avx' in flags else 'no'}, avx2 {'yes' if 'avx2' in flags else 'no'}."]
    msg += ["", "Last error:", err[-1500:]]
    return "\n".join(msg)


def probe(cache_dir):
    """Check the packages and find single-thread XLA flags this JAX accepts."""
    code = ("import sys; sys.path.insert(0, '.'); import jax, jax.numpy as jnp, qiskit, sklearn, scipy; "
            "import bfqml.simulator; jnp.ones(3).sum().block_until_ready(); "
            "print('jax', jax.__version__, '| qiskit', qiskit.__version__, '| devices', jax.devices())")
    last = ""
    for xla in XLA_OPTIONS:
        r = subprocess.run([sys.executable, "-c", code], cwd=CODE, env=child_env(xla, cache_dir),
                           capture_output=True, text=True)
        if r.returncode == 0:
            return child_env(xla, cache_dir), r.stdout.strip()
        last = r.stderr.strip()
        if "XLA_FLAGS" not in last and "Unknown flag" not in last:
            break
    sys.exit(environment_advice(last))


def ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        return None


def repair_tail(path):
    """Drop a last line that a crash cut off, so the next record starts cleanly."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        data = open(path, "rb").read()
        cut = data.rfind(b"\n") + 1
        fh.truncate(cut)


# --------------------------------------------------------------------------- lock
def lock_path(args):
    return os.path.join(args.out_dir, ".scheduler.lock")


def lock_owner(args):
    try:
        pid = int(open(lock_path(args)).read().split()[0])
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError, IndexError):
        return None


# --------------------------------------------------------------------------- actions
def show_plan(todo, target, args, env_info=None):
    by_g = defaultdict(lambda: [0, 0, 0.0])
    for j in todo:
        by_g[j["group"]][0] += 1
        by_g[j["group"]][1] += j["runs"]
        by_g[j["group"]][2] += j["est"]
    print(f"Plan: {len(todo)} jobs, {sum(j['runs'] for j in todo)} method runs still to do "
          f"(of {target} in the selection).")
    print(f"{'group':10s} {'jobs':>5s} {'runs':>6s} {'CPU h':>7s}")
    for g in GROUPS:
        if g in by_g:
            n, r, e = by_g[g]
            print(f"{g:10s} {n:5d} {r:6d} {e / 3600:7.1f}")
    cpu = sum(j["est"] for j in todo)
    heavy = sum(j["est"] for j in todo if j["heavy"])
    wall = max(cpu / max(args.workers, 1), heavy / max(args.max_heavy, 1))
    print(f"Estimate: {cpu / 3600:.1f} CPU hours, about {wall / 3600:.1f} hours with {args.workers} workers "
          f"(at most {args.max_heavy} 16-qubit jobs at once).")
    print("The estimate uses run times measured on a 2-core cloud machine under load. "
          "A recent laptop core is usually faster.")
    if env_info:
        print("Environment:", env_info)


def status(args):
    todo, target = plan(args)
    left = sum(j["runs"] for j in todo)
    owner = lock_owner(args)
    print(f"{target - left} of {target} method runs done, {left} to go in {len(todo)} jobs. "
          f"Scheduler {'running (pid %d)' % owner if owner else 'not running'}.")
    for g in GROUPS:
        gl = [j for j in todo if j["group"] == g]
        if gl:
            print(f"  {g:9s} {sum(j['runs'] for j in gl):5d} runs left, about {sum(j['est'] for j in gl) / 3600:.1f} CPU h")
    failed = os.path.join(args.out_dir, "failed.txt")
    if os.path.exists(failed):
        lines = open(failed).read().strip().splitlines()
        if lines:
            print(f"{len(lines)} failed attempts are listed in {failed}. A rerun retries them.")
    gdirs = [os.path.join(args.out_dir, g) for g in GROUPS]
    unmerged = sum(1 for gd in gdirs if os.path.isdir(gd) for f in os.listdir(gd) if f.endswith(".jsonl"))
    if unmerged:
        print(f"{unmerged} job files are not merged yet. Run --merge when the runs are complete.")


def run(args):
    if lock_owner(args):
        sys.exit(f"Another scheduler is running (pid {lock_owner(args)}). Use --status to follow it.")
    os.makedirs(args.out_dir, exist_ok=True)
    cache = os.path.join(args.out_dir, ".jax_cache")
    env, info = probe(cache)
    todo, target = plan(args)
    show_plan(todo, target, args, info)
    if not todo:
        print("Nothing to run. Use --merge to add the new records to results/raw.")
        return 0
    with open(lock_path(args), "w") as fh:
        fh.write(f"{os.getpid()} {dt.datetime.now().isoformat(timespec='seconds')}\n")
    logs = os.path.join(args.out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    pending = sorted(todo, key=lambda j: -j["est"])        # longest jobs first
    running, finished, n_fail = [], [], 0
    est_total = sum(j["est"] for j in todo)
    t0, last = time.time(), 0.0

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)

    def launch(job):
        cmd, out = command(job, args)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        repair_tail(out)
        log = open(os.path.join(logs, job["name"] + ".log"), "a")
        log.write(f"\n== {dt.datetime.now().isoformat(timespec='seconds')} {' '.join(cmd[:2])} ... "
                  f"methods {job['methods']} seeds {job['seeds']}\n")
        log.flush()
        p = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        return {"job": job, "proc": p, "t0": time.time(), "log": log}

    def progress(force=False):
        nonlocal last
        if not force and time.time() - last < args.report_every:
            return
        last = time.time()
        done_est = sum(f["job"]["est"] for f in finished)
        done_real = sum(f["secs"] for f in finished)
        speed = done_real / done_est if done_est > 0 else 1.0
        left = sum(j["est"] for j in pending) + sum(max(r["job"]["est"] - (time.time() - r["t0"]) / speed, 0)
                                                     for r in running)
        eta = left * speed / max(min(args.workers, len(pending) + len(running)), 1)
        runs_done = sum(f["job"]["runs"] for f in finished if f["rc"] == 0)
        print(f"[{dt.datetime.now():%H:%M:%S}] jobs {len(finished)}/{len(todo)} finished ({n_fail} failed), "
              f"{len(running)} running | runs {runs_done}/{sum(j['runs'] for j in todo)} | "
              f"elapsed {fmt_h(time.time() - t0)} | ETA ~{fmt_h(eta)}", flush=True)

    try:
        while pending or running:
            started = True
            while started and len(running) < args.workers:
                started = False
                heavy_now = sum(r["job"]["heavy"] for r in running)
                for i, j in enumerate(pending):
                    if j["heavy"] and heavy_now >= args.max_heavy:
                        continue
                    running.append(launch(pending.pop(i)))
                    started = True
                    break
            time.sleep(2)
            changed = False
            for r in list(running):
                rc = r["proc"].poll()
                if rc is None:
                    continue
                r["log"].close()
                running.remove(r)
                secs = time.time() - r["t0"]
                finished.append({"job": r["job"], "rc": rc, "secs": secs})
                changed = True
                if rc != 0:
                    n_fail += 1
                    with open(os.path.join(args.out_dir, "failed.txt"), "a") as fh:
                        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} {r['job']['name']} "
                                 f"exit {rc} log {os.path.join(logs, r['job']['name'] + '.log')}\n")
                    print(f"  failed: {r['job']['name']} (exit {rc}), see its log", flush=True)
            progress(force=changed)
    except KeyboardInterrupt:
        print("\nStopping the running jobs ...", flush=True)
        for r in running:
            if r["proc"].poll() is None:
                r["proc"].send_signal(signal.SIGINT)
        deadline = time.time() + 30
        for r in running:
            try:
                r["proc"].wait(timeout=max(1.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                r["proc"].kill()
            r["log"].close()
        print("Stopped. Run the same command again to resume.")
        return 130
    finally:
        if os.path.exists(lock_path(args)) and lock_owner(args) in (None, os.getpid()):
            os.remove(lock_path(args))
    print(f"All jobs finished in {fmt_h(time.time() - t0)} ({n_fail} failed). "
          f"Next: python experiments/run_more_seeds.py --merge --rebuild")
    return 1 if n_fail else 0


def merge(args):
    if lock_owner(args):
        sys.exit("The scheduler is still running. Merge after it has finished.")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    total = 0
    for g in args.groups:
        gdir = os.path.join(args.out_dir, g)
        files = sorted(f for f in os.listdir(gdir) if f.endswith(".jsonl")) if os.path.isdir(gdir) else []
        if not files:
            continue
        target = os.path.join(args.raw_dir, f"{g}.jsonl")
        if os.path.exists(target):
            shutil.copy2(target, target + f".bak-{stamp}")
        mdir = os.path.join(gdir, "merged")
        os.makedirs(mdir, exist_ok=True)
        n = 0
        with open(target, "a") as out:
            for f in files:
                for r in read_jsonl(os.path.join(gdir, f)):
                    out.write(json.dumps(r) + "\n")
                    n += 1
                dest = os.path.join(mdir, f)
                if os.path.exists(dest):
                    dest = os.path.join(mdir, f"{f[:-6]}.{stamp}.jsonl")
                shutil.move(os.path.join(gdir, f), dest)
        total += n
        print(f"{g}: appended {n} records from {len(files)} files to {target} (backup {os.path.basename(target)}.bak-{stamp})")
    if not total:
        print("Nothing to merge.")
    return 0


def rebuild():
    """Recompute the statistics, tables and figures of the paper from results/raw."""
    for script in ["analysis.py", "tables.py", "figures.py"]:
        print(f"== python paper/{script}", flush=True)
        r = subprocess.run([sys.executable, os.path.join(CODE, "paper", script)], cwd=CODE)
        if r.returncode != 0:
            sys.exit(f"paper/{script} failed (exit {r.returncode}).")
    print("paper/numbers.json, paper/tables/*.tex and paper/figures/* are rebuilt.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS, help="result groups (default: all)")
    ap.add_argument("--seeds", nargs="+", help="seeds, e.g. 5-9 or 5 6 7 (default: 3-9 for scaling, 5-9 otherwise)")
    ap.add_argument("--datasets", nargs="+", choices=["moons", "random"])
    ap.add_argument("--qubits", nargs="+", type=int, help="only settings with these qubit counts (4, 8, 12, 16)")
    ap.add_argument("--methods", nargs="+", help="only these methods of each setting")
    ap.add_argument("--skip-versions", action="store_true",
                    help="skip the earlier FedTorus versions (noSelect, noMom, G); their tables then keep fewer seeds")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel jobs, one CPU thread each (default: CPU count minus one)")
    ap.add_argument("--max-heavy", type=int, default=None,
                    help="16-qubit jobs at once, about 1 GB of memory each (default: from installed memory)")
    ap.add_argument("--no-ckpt", action="store_true", help="no per-round checkpoints")
    ap.add_argument("--report-every", type=float, default=120.0, help="seconds between progress lines")
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--out-dir", default=None, help="default: <raw-dir>/more")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and an estimate, run nothing")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    ap.add_argument("--merge", action="store_true", help="append finished records to results/raw/<group>.jsonl")
    ap.add_argument("--rebuild", action="store_true", help="rebuild tables, figures and the report")
    args = ap.parse_args()
    args.seeds = parse_seeds(args.seeds) if args.seeds else None
    if args.seeds and any(s >= 1000 for s in args.seeds):
        sys.exit("Seeds of 1000 and above are development seeds and must stay unused for evaluation.")
    args.raw_dir = os.path.abspath(args.raw_dir)
    args.out_dir = os.path.abspath(args.out_dir or os.path.join(args.raw_dir, "more"))
    if args.max_heavy is None:
        gb = ram_gb()
        args.max_heavy = min(args.workers, max(1, int(gb // 1.5))) if gb else args.workers

    if args.status:
        return status(args)
    if args.dry_run:
        todo, target = plan(args)
        show_plan(todo, target, args)
        for j in sorted(todo, key=lambda j: -j["est"])[:args.workers]:
            print(f"  first: {j['name']}  methods {' '.join(j['methods'])}")
        return 0
    if args.merge or args.rebuild:
        if args.merge:
            merge(args)
        if args.rebuild:
            rebuild()
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
