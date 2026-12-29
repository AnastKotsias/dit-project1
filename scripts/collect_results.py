#!/usr/bin/env python3
# collects every finished verify run into the summary tables
# usage: scripts/collect_results.py [runs_dir] [results_dir], default runs and results/project3
# writes <results_dir>/summary-retrieval.csv and summary-fixed.csv
# one row per run, matcher and query group (all, illumination, viewpoint)
import csv
import sys
from pathlib import Path

# query groups by sequence prefix, "" for all queries
GROUPS = [("all", ""), ("illumination", "i_"), ("viewpoint", "v_")]
MATCHERS = ["classic", "lg"]
# options of each method in run.tsv, in command-line order
METHOD_OPTIONS = {
    "exact": [],
    "lsh": ["k", "L", "w"],
    "hypercube": ["k", "w", "probes", "M"],
    "ivfflat": ["kclusters", "nprobe"],
    "ivfpq": ["kclusters", "nprobe", "m", "nbits"],
}
SET_ORDER = {"validation": 0, "test": 1}
METHOD_ORDER = {method: i for i, method in enumerate(METHOD_OPTIONS)}
MATCHING = ["rho", "tau", "T", "p", "adaptive"]

# queries.tsv fields, the per-query means of the summary
QUERY_FIELDS = ["query_id", "matcher", "candidates", "recall_C", "ann_overlap_C",
                "R5_before", "R10_before", "AP10_before", "R5_after", "R10_after", "AP10_after",
                "search_ms", "match_ms", "verify_ms", "total_ms"]
QUERY_MEANS = [("recall_C", "recall_C"), ("ann_overlap_C", "ann_overlap_C"),
               ("R5_before", "R5_before"), ("R10_before", "R10_before"),
               ("mAP10_before", "AP10_before"), ("R5_after", "R5_after"),
               ("R10_after", "R10_after"), ("mAP10_after", "AP10_after"),
               ("search_ms", "search_ms"), ("match_ms", "match_ms"),
               ("verify_ms", "verify_ms"), ("total_ms", "total_ms")]
RETRIEVAL_COLUMNS = (["set", "repr", "method", "params", "D", "distractors", "C"] + MATCHING +
                     ["matcher", "group", "queries", "below_C"] +
                     [name for name, _ in QUERY_MEANS] +
                     ["index_build_s", "lightglue_s", "run_total_s"])

# results-*.tsv fields of fixed mode
PAIR_FIELDS = ["query_id", "target_id", "matches", "gt_matches", "gt_match_fraction",
               "inliers", "est_match_fraction", "valid_H", "corner_px", "success",
               "match_ms", "ransac_ms"]
FIXED_COLUMNS = (["set"] + MATCHING +
                 ["matcher", "group", "pairs", "mean_gt_fraction", "mean_est_fraction",
                  "mean_corner_px", "success_rate", "valid_rate", "match_ms", "ransac_ms",
                  "lightglue_s", "run_total_s"])


def read_record(path):
    # run.tsv: "key value" lines
    with open(path, encoding="utf-8") as file:
        return dict(line.rstrip("\n").split("\t", 1) for line in file)


def read_rows(path, fields):
    # a TSV without header, every line with all the fields
    rows = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            values = line.rstrip("\n").split("\t")
            if len(values) != len(fields):
                raise RuntimeError(f"{path}: {len(values)} fields instead of {len(fields)}")
            rows.append(dict(zip(fields, values)))
    return rows


def mean(values):
    # NA values left out, NA if none is left
    numbers = [float(value) for value in values if value != "NA"]
    return f"{sum(numbers) / len(numbers):.4f}" if numbers else "NA"


def same(first, second):
    # the pair values are rounded, so the means may differ in the 4th decimal
    if "NA" in (first, second):
        return first == second
    return abs(float(first) - float(second)) <= 1e-4


def in_group(query_id, prefix):
    # i_ illumination, v_ viewpoint, "" every query
    return query_id.startswith(prefix)


def retrieval_rows(record, run):
    # one row per matcher and group, the means of queries.tsv
    # params: the method options, e.g. "kclusters=16 nprobe=4"
    params = " ".join(f"{key}={record[key]}" for key in METHOD_OPTIONS[record["method"]])
    queries = read_rows(run / "queries.tsv", QUERY_FIELDS)
    rows = []
    for matcher in MATCHERS:
        for group, prefix in GROUPS:
            selected = [query for query in queries
                        if query["matcher"] == matcher and in_group(query["query_id"], prefix)]
            if not selected:
                continue
            row = {key: record[key] for key in ["set", "repr", "method", "D", "distractors", "C"]}
            row.update({key: record[key] for key in MATCHING})
            row.update(params=params, matcher=matcher, group=group, queries=len(selected))
            # queries whose index returned fewer than C candidates
            row["below_C"] = sum(int(query["candidates"]) < int(record["C"]) for query in selected)
            for name, field in QUERY_MEANS:
                row[name] = mean(query[field] for query in selected)
            row["index_build_s"] = record["index_build_s"]
            row["lightglue_s"] = record["lightglue_s"]
            row["run_total_s"] = record["total_s"]
            rows.append(row)
    return rows


def fixed_rows(record, run):
    # per-split summary of verify, to check the "all" rows against
    summary = {}
    with open(run / "summary-fixed.tsv", encoding="utf-8") as file:
        for line in file:
            values = line.rstrip("\n").split("\t")
            summary[values[1]] = values[2:]
    # one row per matcher and group, the means of results-*.tsv
    rows = []
    for matcher in MATCHERS:
        pairs = read_rows(run / f"results-{matcher}.tsv", PAIR_FIELDS)
        for group, prefix in GROUPS:
            selected = [pair for pair in pairs if in_group(pair["query_id"], prefix)]
            if not selected:
                continue
            row = {"set": record["set"]}
            row.update({key: record[key] for key in MATCHING})
            row.update(matcher=matcher, group=group, pairs=len(selected))
            row["mean_gt_fraction"] = mean(pair["gt_match_fraction"] for pair in selected)
            row["mean_est_fraction"] = mean(pair["est_match_fraction"] for pair in selected)
            row["mean_corner_px"] = mean(pair["corner_px"] for pair in selected)
            # failed estimates count in the denominator
            row["success_rate"] = mean(pair["success"] for pair in selected)
            row["valid_rate"] = mean(pair["valid_H"] for pair in selected)
            row["match_ms"] = mean(pair["match_ms"] for pair in selected)
            row["ransac_ms"] = mean(pair["ransac_ms"] for pair in selected)
            row["lightglue_s"] = record["lightglue_s"]
            row["run_total_s"] = record["total_s"]
            # the four "all" means must equal the ones verify wrote
            if group == "all":
                found = [row[key] for key in ["mean_gt_fraction", "mean_est_fraction",
                                              "mean_corner_px", "success_rate"]]
                if not all(map(same, found, summary[matcher])):
                    raise RuntimeError(f"{run}: {matcher} means differ from summary-fixed.tsv")
            rows.append(row)
    return rows


def write_csv(path, columns, rows):
    # header line, then one line per row
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    results_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "results/project3")
    retrieval = []
    fixed = []
    # verify writes run.tsv last, so only finished runs are read
    for record_path in sorted(runs_dir.glob("*/run.tsv")):
        record = read_record(record_path)
        if record["mode"] == "retrieval":
            retrieval += retrieval_rows(record, record_path.parent)
        else:
            fixed += fixed_rows(record, record_path.parent)

    # stable order: set, repr, method, options, D, C, matching, matcher, group
    group_order = {group: i for i, (group, _) in enumerate(GROUPS)}
    # adaptive 1 before 0 for the same rho, tau, T
    matching_key = lambda row: (float(row["rho"]), float(row["tau"]), int(row["T"]),
                                -int(row["adaptive"]))
    retrieval.sort(key=lambda row: (
        SET_ORDER[row["set"]], row["repr"], METHOD_ORDER[row["method"]], row["params"],
        int(row["D"]), int(row["C"]), matching_key(row), MATCHERS.index(row["matcher"]),
        group_order[row["group"]]))
    fixed.sort(key=lambda row: (SET_ORDER[row["set"]], matching_key(row),
                                MATCHERS.index(row["matcher"]), group_order[row["group"]]))

    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "summary-retrieval.csv", RETRIEVAL_COLUMNS, retrieval)
    write_csv(results_dir / "summary-fixed.csv", FIXED_COLUMNS, fixed)
    print(f"{len(retrieval)} retrieval and {len(fixed)} fixed rows written to {results_dir}")


if __name__ == "__main__":
    main()
