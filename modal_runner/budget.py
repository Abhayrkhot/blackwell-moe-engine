"""Hard spending cap for Modal. A run starts only if its worst case still fits."""

import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEDGER = ROOT / "state/ledger.json"
CAP = 12.75                 # USD for this project; about $13.14 of credit was left when it started
B300 = 0.002497             # USD per second, modal.com/pricing 2026-12-28
CPU, MEM = 0.0000131, 0.00000222  # per core-second, per GiB-second
CORES, GIB = 4, 32
RATE = B300 + CORES * CPU + GIB * MEM
START_S = 30                # assumed billed container start and idle time per run
OVERHEAD_S = 90             # container start and shutdown that the timeout does not cover


def metered() -> float:
    """What Modal says the workspace has used this month (can lag by minutes)."""
    out = subprocess.run(["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True)
    d = json.loads(out.stdout)["metered_cost_breakdown"]
    return sum(float(v) for k, v in d.items() if k != "network_egress")


def load():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else None


def save(d):
    LEDGER.parent.mkdir(exist_ok=True)
    LEDGER.write_text(json.dumps(d, indent=1) + "\n")


def spent(d) -> float:
    """The larger of our own estimate and Modal's meter. A run with no recorded end counts in full."""
    own = sum(r.get("cost", r["worst"]) for r in d["runs"])
    month = time.strftime("%Y-%m")
    return max(own, metered() - d["start_metered"]) if month == d["month"] else own


def reserve(stage: str, timeout_s: int) -> dict:
    d = load() or dict(cap=CAP, month=time.strftime("%Y-%m"), start_metered=metered(), runs=[])
    used, worst = spent(d), round((timeout_s + OVERHEAD_S) * RATE, 4)
    if used + worst > d["cap"]:
        raise SystemExit(f"STOP: used ${used:.2f}, this run could cost ${worst:.2f}, cap is ${d['cap']:.2f}")
    run = dict(stage=stage, start=time.strftime("%F %T"), timeout_s=timeout_s, worst=worst)
    d["runs"].append(run)
    save(d)
    print(f"budget: used ${used:.2f} of ${d['cap']:.2f}; this run at most ${worst:.2f}")
    return d


def settle(d: dict, wall_s: float, ok: bool):  # wall_s: billed container seconds
    d["runs"][-1].update(wall_s=round(wall_s, 1), cost=round(wall_s * RATE, 4), ok=ok)
    save(d)
    print(f"budget: run took {wall_s:.0f}s, about ${wall_s * RATE:.2f}; total ${spent(d):.2f} of ${d['cap']:.2f}")


if __name__ == "__main__":
    d = load()
    print(f"used ${spent(d):.2f} of ${d['cap']:.2f}" if d else "no runs yet")
