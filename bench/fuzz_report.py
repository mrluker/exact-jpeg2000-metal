"""One line for validate.sh from a fuzz.py JSON: "findings: N" (N counted from the JSON, so validation fails on the
count, not on what a log's last line shows), the slowest case against the limit, the cases both refuse, then every
finding on its own line.

python -I bench/fuzz_report.py <fuzz json>
"""
import json
import sys

d = json.load(open(sys.argv[1]))
f = d.get("findings", [])
c = d.get("counts", {})
print(f"findings: {len(f)}; cases {sum(c.values())}; slowest {d.get('slowest_case_seconds', '?')} s of "
      f"{d.get('timeout', '?')} s; both refuse {c.get('both_refuse', 0)}")
for x in f:
    print("  finding:", {k: v for k, v in x.items() if k != "detail"}, (x.get("detail") or "")[:200])
