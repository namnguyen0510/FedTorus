"""Re-run one method over every configuration of the campaign in which it
appears (used after giving FA-LD the same validation-selected predictive
options as the other Bayesian methods).  Results append to the group files;
make_tables keeps the latest record per (setting, method, seed)."""
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from experiments.orchestrate import COMMON, HP, RAW, jobs  # noqa: E402

method = sys.argv[1]
max_q = int(sys.argv[2]) if len(sys.argv) > 2 else 8
min_q = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ds_filter = os.environ.get("DS")
for g, ds, d, n, a, m, extra in jobs():
    if m != method or g == "scaling" or not (min_q <= n <= max_q) or (ds_filter and ds != ds_filter):
        continue
    if os.environ.get("SKIP_SELECTED"):          # skip configurations already re-run with validated aggregation
        f = os.path.join(RAW, f"{g}.jsonl")
        sc = {"--noisy_frac": "noisy_frac", "--shots": "shots"}
        done_seeds = set()
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                if (r["method"] == m and r["dataset"] == ds and r["d"] == d and r["qubits"] == n
                        and str(r["alpha"]) in (a, str(float(a))) and r.get("hp", {}).get(os.environ.get("SKIP_KEY", "select_val"))
                        and bool(r.get("wrap")) == ("--wrap" in extra)
                        and (r.get("shots", 0) > 0) == ("--shots" in extra)
                        and (r.get("noisy_frac", 0) > 0) == ("--noisy_frac" in extra)):
                    done_seeds.add(r["seed"])
        if len(done_seeds) >= 5:
            print("skip", g, ds, d, a, extra, flush=True)
            continue
        seeds = [str(x) for x in range(5) if x not in done_seeds]
    else:
        seeds = ["0", "1", "2", "3", "4"]
    cmd = [sys.executable, os.path.join(HERE, "run_benchmark.py"), "--dataset", ds, "--d", str(d), "--qubits", str(n),
           "--alpha", a, "--methods", m, "--seeds", *seeds, "--hp", json.dumps(HP), "--tag", g,
           "--out", os.path.join(RAW, f"{g}.jsonl")] + COMMON + list(extra) + os.environ.get("EXTRA_ARGS", "").split()
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(g, ds, d, a, extra, "rc", r.returncode, flush=True)
