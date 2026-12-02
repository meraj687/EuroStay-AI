"""Turn pip-audit JSON into GitHub error annotations; exit 1 if anything vulnerable was found.

Annotations show up on the run's summary page, so the failing package is
visible without digging through logs.
"""
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
findings = [
    (dep["name"], dep["version"], vuln["id"], ", ".join(vuln["fix_versions"]) or "none yet")
    for dep in report.get("dependencies", [])
    for vuln in dep.get("vulns", [])
]
for name, version, vuln_id, fix in findings:
    print(f"::error title=Vulnerable dependency::{name} {version}: {vuln_id} (fixed in {fix})")
skipped = [d["name"] for d in report.get("dependencies", []) if d.get("skip_reason")]
if skipped:
    print(f"::notice title=Not audited::{', '.join(skipped)} (not found on PyPI, e.g. CPU-only torch builds)")
print(f"{len(findings)} vulnerable findings")
sys.exit(1 if findings else 0)
