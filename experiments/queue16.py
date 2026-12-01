"""Complete the 16-qubit scaling study with a small shared job queue.

usage: python experiments/queue16.py <worker_id>

Every job is one run_benchmark.py call at the 16-qubit budget (R = 15,
E = 2, n_test = 300, 16 Monte Carlo samples, Dir(0.3)). Workers claim jobs
with an atomic mkdir, so two or more workers can share the list. A seed is
skipped when a matching 16-qubit record already exists, so the queue
resumes after a restart. Each worker writes its own output file, which is
appended to results/raw/scaling.jsonl afterwards.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))   # repository root
RAW = os.path.join(ROOT, "results", "raw")
LOCKS = os.path.join(RAW, "_q16_locks")
sys.path.insert(0, HERE)
from orchestrate import SCALING_HP, COMMON  # noqa: E402

# (dataset, method, seeds); the longest jobs first so that the two workers finish together
JOBS = [("moons", "FedTorus-noMom", [0]), ("moons", "FedTorus-noMom", [1]), ("moons", "FedTorus-noMom", [2]),
        ("random", "FedTorus-noMom", [2]),
        ("moons", "FedTorus", [0]), ("moons", "FedTorus", [1]), ("moons", "FedTorus", [2]),
        ("random", "FedTorus", [2]),
        ("moons", "pFedBayes", [0]), ("moons", "pFedBayes", [1]), ("moons", "pFedBayes", [2]),
        ("random", "pFedBayes", [0]), ("random", "pFedBayes", [1]), ("random", "pFedBayes", [2]),
        ("moons", "FedProx", [0, 1, 2]), ("moons", "FOLA", [0, 1, 2]), ("random", "FedProx", [0, 1, 2]),
        ("moons", "FedAvg", [0, 1, 2]), ("moons", "FedAvgM", [0, 1, 2]),
        ("random", "FedAvg", [2]), ("random", "FedAvgM", [2]), ("random", "FOLA", [2])]
HP16 = {k: dict(v) for k, v in SCALING_HP.items()}
HP16["FedTorus-noMom"]["scales"] = [1.0]          # the second version, as FedTorus at 12 and 16 qubits
EXTRA = ["--ntest", "300", "--mc_samples", "16", "--rounds", "15", "--epochs", "2", "--eval_every", "15", "--ckpt"]


def boot_id():
    try:
        return open("/proc/sys/kernel/random/boot_id").read().strip()
    except OSError:
        return "unknown"


def existing_seeds(ds, m):
    """Seeds that already have a 16-qubit record of the current configuration."""
    have = set()
    for f in os.listdir(RAW):
        if not (f.startswith("scaling") and f.endswith(".jsonl")):
            continue
        for line in open(os.path.join(RAW, f)):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("qubits") != 16 or r.get("dataset") != ds or r.get("method") != m:
                continue
            if m == "FedTorus" and r.get("hp", {}).get("server_mom") != 0.5:
                continue  # an earlier FedTorus version, kept under another name
            have.add(int(r["seed"]))
    return have


def claim(name):
    path = os.path.join(LOCKS, name)
    try:
        os.mkdir(path)
    except FileExistsError:
        if os.path.exists(os.path.join(path, "done")):
            return False
        try:
            owner = json.load(open(os.path.join(path, "owner.json")))
        except (OSError, json.JSONDecodeError):
            owner = {}
        alive = owner.get("boot") == boot_id() and os.path.exists(f"/proc/{owner.get('pid', -1)}")
        if alive:
            return False
    json.dump({"boot": boot_id(), "pid": os.getpid()}, open(os.path.join(path, "owner.json"), "w"))
    return True


def main():
    wid = int(sys.argv[1])
    os.makedirs(LOCKS, exist_ok=True)
    out = os.path.join(RAW, f"scaling_q16_w{wid}.jsonl")
    log = os.path.join(RAW, f"_q16_log_w{wid}.txt")
    for ds, m, seeds in JOBS:
        name = f"{ds}-{m}-{'-'.join(map(str, seeds))}"
        if not claim(name):
            continue
        todo = [s for s in seeds if s not in existing_seeds(ds, m)]
        if todo:
            cmd = [sys.executable, os.path.join(HERE, "run_benchmark.py"), "--dataset", ds, "--d", "16",
                   "--qubits", "16", "--alpha", "0.3", "--methods", m, "--seeds", *map(str, todo),
                   "--hp", json.dumps(HP16), "--tag", "scaling", "--out", out] + COMMON + EXTRA
            r = subprocess.run(cmd, capture_output=True, text=True)
            with open(log, "a") as fh:
                fh.write(f"== {name} seeds {todo}\n" + "\n".join(l for l in r.stdout.splitlines() if "Warn" not in l) + "\n")
                if r.returncode != 0:
                    fh.write("ERROR\n" + r.stderr[-3000:] + "\n")
            if r.returncode != 0:
                continue
        open(os.path.join(LOCKS, name, "done"), "w").close()


if __name__ == "__main__":
    main()
