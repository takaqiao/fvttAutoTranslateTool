import json
import os
from pathlib import Path
import re
import subprocess

from qa_inputs import digest, locations, parser_for, pinned, tests_at, write_json


parser = parser_for("Run candidate tests with pinned baseline and fixture receipts.")
parser.add_argument("--jobs", type=int, default=4, help="maximum concurrent Node test processes")
parser.add_argument("files", nargs="*", help="specific .test.mjs paths relative to the module")
args = parser.parse_args()
if args.jobs < 1:
    parser.error("jobs must be positive")
inputs, root, source, qa = locations(args)
base_receipt = pinned(root, inputs["baseline"]["suite"])
fixture_receipt = pinned(root, inputs["fixtures"])
baseline = json.loads(base_receipt.read_bytes())
reference = json.loads(fixture_receipt.read_bytes())
historical = {file for file in baseline["command"] if file.endswith(".test.mjs")}
discovered = tests_at(source)
if args.files:
    files = [Path(file).as_posix() for file in args.files]
    if len(set(files)) != len(files) or set(files) - discovered:
        parser.error("the selected tests must be distinct paths under tests/ or tools/")
else:
    files = sorted(discovered)
if not files:
    parser.error("no .test.mjs files found under tests/ or tools/")

env = os.environ.copy()
for name, fixture in reference["inputs"].items():
    if fixture["sha256"] and digest(Path(fixture["path"])) != fixture["sha256"]:
        raise SystemExit(f"Fixture differs: {name}")
    env[name] = fixture["path"]


def source_files():
    paths = [source / file for file in files] if args.files else source.rglob("*")
    return {file.relative_to(source).as_posix(): digest(file) for file in paths if file.is_file()}


before = source_files()

sidecar = qa / f"{args.label}-files.ndjson"
tap = qa / f"{args.label}.tap"
stderr = qa / f"{args.label}.stderr.log"
sidecar.write_text("", encoding="utf-8")
command = ["node", "--test", "--test-reporter=tap", "--test-reporter-destination=stdout",
           "--test-reporter=" + Path(__file__).resolve().with_name("file-results.mjs").as_uri(),
           "--test-reporter-destination=" + str(sidecar), f"--test-concurrency={args.jobs}", *files]
with tap.open("wb") as out, stderr.open("wb") as err:
    result = subprocess.run(command, cwd=source, env=env, stdout=out, stderr=err)

lines = tap.read_text(encoding="utf-8", errors="replace").splitlines()
summary = [line for line in lines if re.match(r"^# (tests|suites|pass|fail|cancelled|skipped|todo|duration_ms) ", line)]
totals = {line.split()[1]: int(line.split()[2]) for line in summary if not line.startswith("# duration_ms ")}
failures = [line for line in lines if line.lstrip().startswith("not ok ")]
after = source_files()
changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
file_results = {}
for line in sidecar.read_text(encoding="utf-8").splitlines():
    info = json.loads(line)
    name = Path(info["entryFile"]).relative_to(source).as_posix()
    if name in file_results or name not in files:
        raise SystemExit(f"Unexpected per-file summary: {name}")
    file_results[name] = {**info["counts"], "success": info["success"], "sha256": before[name]}

missing = sorted(set(files) - file_results.keys())
bad = sorted(name for name, entry in file_results.items() if not entry["success"])
incomplete = sum(file["tests"] for file in file_results.values()) != totals.get("tests") or not totals.get("tests")
retired = sorted(historical - discovered)
skips_or_failures = any(totals.get(key) != 0 for key in ("fail", "cancelled", "skipped", "todo"))
failed = changed or missing or bad or incomplete or skips_or_failures or (retired and not args.files)
report = {
    "label": args.label, "source": str(source), "node": subprocess.check_output(["node", "--version"], text=True).strip(),
    "status": result.returncode or int(bool(failed)),
    "nodeStatus": result.returncode, "baselineReceiptSha256": digest(base_receipt),
    "fixtureReceiptSha256": digest(fixture_receipt), "fixtures": len(reference["inputs"]),
    "retiredFiles": retired,
    "testFiles": len(files), "historicalFiles": len(historical), "additionalFiles": sorted(set(files) - historical),
    "inputConfigSha256": digest(args.inputs), "baselineReceipt": str(base_receipt), "fixtureReceipt": str(fixture_receipt),
    "hashScope": "selected tests" if args.files else "complete module", "sourceSha256": before,
    "changedDuringRun": changed, "summary": summary, "failedTests": failures, "failedFiles": bad,
    "missingFileSummaries": missing, "testCountMismatch": bool(incomplete), "fileResults": file_results, "command": command,
}
write_json(qa / f"{args.label}.json", report)
print(f"{args.label}: {len(files)} test files, {len(reference['inputs'])} fixture inputs, status {report['status']}")
print("\n".join([*summary, *failures]))
if bad or missing or changed or incomplete:
    print(f"Failed files: {bad}; missing summaries: {missing}; count mismatch: {bool(incomplete)}; changed: {changed}")
raise SystemExit(report["status"])
