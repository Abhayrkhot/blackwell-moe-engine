"""Print the newest build's rows of a result file: python3 scripts/show.py glu [key=value ...]"""
import json
import sys

rows = [json.loads(x) for x in open(f"results/{sys.argv[1]}.jsonl")]
want = dict(a.split("=") for a in sys.argv[2:])
for r in rows:
    if r["build"] == rows[-1]["build"] and all(str(r["key"].get(k)) == v for k, v in want.items()):
        print(" ".join(f"{k}={v}" for k, v in {**r["key"], **{k: v for k, v in r.items() if k not in ("key", "build", "row_s")}}.items())[:700])
