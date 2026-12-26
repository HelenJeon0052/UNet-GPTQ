"""Recompute C12F0 scores and compare with existing tables without replacing them."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

from ..paired import check, load, sha, write_json
from . import coarse12 as c
from . import coarse12_stats as stats


def table_digest(rows):
    # Match roi_eval.write_csv without writing a second copy of per-ROI data.
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return hashlib.sha256(stream.getvalue().encode("utf-8")).hexdigest()


def verify(args):
    plan, cases, _ = c.prepare(args)
    folder = args.out
    tables = folder/"results"
    proof = load(tables/"verification.json")
    gate = load(folder/"gate.json")
    check(plan == load(folder/"plan.json") and sha(folder/"plan.json") == proof["plan"] == gate["plan"]
          and sha(folder/"schedules.csv") == proof["schedules"] and sha(folder/"gate.json") == proof["gate"]
          and gate["passed"] and sha(Path(stats.__file__)) == proof["code"], "different run or scoring code")
    check(all(sha(folder/(k+"-gate.npz")) == v for k,v in gate["archives"].items()), "changed gate")
    check(all(sha(tables/k) == v for k,v in proof["files"].items()), "changed results")
    roi, slices, replay = stats.collect(args, plan, cases)
    with (tables/"replay.jsonl").open() as f:
        check(len(replay) == 917 and replay == [json.loads(line) for line in f], "changed replay")
    summary, contrasts, exams = stats.aggregate(plan, roi, slices)
    for name, rows in (("summary",summary), ("contrasts",contrasts), ("exam_deltas",exams),
                       ("roi_paired",roi), ("slices",slices)):
        check(table_digest(rows) == proof["files"][name+".csv"], "different scores in " + name)
    output = folder/"recheck/comparison.json"
    output.parent.mkdir(exist_ok=True)
    record = dict(verified=True, original=sha(tables/"verification.json"), archives=len(replay),
                  matched_tables=proof["files"], gate=proof["gate"], plan=proof["plan"])
    if output.exists():
        check(load(output) == record, "different earlier verification")
    else:
        write_json(output, record)
    print("Verified 917 archives and five score tables")


if __name__ == "__main__":
    os.umask(0o077)
    args = c.v.parse()
    check(args.action == "score", "use score with the existing C12F0 output")
    verify(args)
