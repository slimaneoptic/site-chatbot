"""python -m sitebriefs companies.csv config.json  (CSV columns: company,website) -> briefs.json"""
import csv
import json
import logging
import sys

from .config import Config
from .pipeline import run

logging.basicConfig(level=logging.INFO, format="%(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
cfg = Config(**(json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}))
with open(sys.argv[1], newline="") as f:
    briefs = run([(r["company"], r["website"]) for r in csv.DictReader(f)], cfg)
with open("briefs.json", "w") as f:
    json.dump([b.model_dump() for b in briefs], f, indent=1, ensure_ascii=False)
ok = sum(b.status == "ok" and bool(b.facts) for b in briefs)
print(f"{ok}/{len(briefs)} with a brief, {sum(len(b.facts) for b in briefs)} facts kept, "
      f"{sum(len(b.dropped) for b in briefs)} dropped, ${sum(b.cost_usd for b in briefs):.4f}")
