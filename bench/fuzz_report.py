"""One line for validate.sh from a fuzz.py JSON: "findings: N" (N counted from the JSON, so validation fails on the
count, not on what a log's last line shows), the slowest case against the limit, the cases both refuse, then every
finding on its own line. The cases with a result must be the cases the run was asked for: each one missing (or
extra) counts as a finding too. Exit status 1 when N is not 0 or the JSON cannot be read.

python -I bench/fuzz_report.py <fuzz json>
"""
import json
import sys

try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError) as e:
    print(f"findings: 1; no fuzz result ({type(e).__name__}: {e})")
    print("  finding: the fuzz run wrote no readable JSON")
    sys.exit(1)
f = d.get("findings", [])
c = d.get("counts", {})
done = sum(c.values())
missing = abs(int(d.get("cases", -1)) - done)
print(f"findings: {len(f) + missing}; cases {done}; slowest {d.get('slowest_case_seconds', '?')} s of "
      f"{d.get('timeout', '?')} s; both refuse {c.get('both_refuse', 0)}")
if missing:
    print(f"  finding: {done} cases have a result, the run was asked for {d.get('cases')}")
for x in f:
    print("  finding:", {k: v for k, v in x.items() if k != "detail"}, (x.get("detail") or "")[:200])
sys.exit(1 if f or missing else 0)
