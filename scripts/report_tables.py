#!/usr/bin/env python3
# writes the LaTeX tables and pgfplots figures of report 3 from the summary files
# usage: scripts/report_tables.py [results_dir] [out_dir], default results/project3 report/generated
# reads <results_dir>/summary-retrieval.csv, summary-fixed.csv (scripts/collect_results.py)
# and prepare.tsv (the copy of cache/prepare.tsv)
import csv
import sys
from pathlib import Path

# A and B retrieve with BoVW, C and D with DINO, A and C match with the classic matcher
SYSTEMS = [("A", "bovw", "classic"), ("B", "bovw", "lg"),
           ("C", "dino", "classic"), ("D", "dino", "lg")]
REPRS = ["bovw", "dino"]
REPR_NAMES = {"bovw": "BoVW", "dino": "DINO"}
MATCHER_NAMES = {"classic": "Κλασικός", "lg": "LightGlue"}
METHODS = ["exact", "lsh", "hypercube", "ivfflat", "ivfpq"]
METHOD_NAMES = {"exact": "Exact", "lsh": "LSH", "hypercube": "Hypercube",
                "ivfflat": "IVFFlat", "ivfpq": "IVFPQ"}
GROUPS = ["all", "illumination", "viewpoint"]
GROUP_NAMES = {"all": "Όλα", "illumination": "Illum.", "viewpoint": "View."}
D_VALUES = ["1000", "5000", "10000", "25000"]
D_NAMES = {"1000": "1k", "5000": "5k", "10000": "10k", "25000": "25k"}
C_VALUES = ["20", "50", "100"]
# the set of every table, the D and C of the system comparison
SET = "test"
MAIN_D = "10000"
MAIN_C = "50"
# one colour and mark per system, so the lines of a representation share the colour
SYSTEM_STYLES = {"A": "blue, mark=square*", "B": "blue, mark=triangle*",
                 "C": "red, mark=square*", "D": "red, mark=triangle*"}
REPR_COLORS = {"bovw": "blue", "dino": "red"}
# sweep of the matching phase, one value changed at a time from the base (rho, tau, T, adaptive)
SWEEPS = ([(r, "3", "2000", "1") for r in ["0.7", "0.75", "0.8", "0.85", "0.9"]] +
          [("0.8", t, "2000", "1") for t in ["1", "2", "3", "5", "8"]] +
          [("0.8", "3", t, "1") for t in ["500", "1000", "2000", "5000"]] +
          [("0.8", "3", t, "0") for t in ["500", "1000", "2000", "5000"]] +
          [("0.8", "5", t, "0") for t in ["500", "1000", "2000", "5000"]])


def fmt(value):
    # rates as .913, as in the first reports, 1.000 kept
    if value is None:
        return "NA"
    text = f"{value:.3f}"
    return text[1:] if text.startswith("0.") else text


def delta(value):
    # signed difference, with a typeset minus
    return ("+" if value >= 0 else "$-$") + fmt(abs(value))


def pixels(value):
    # corner errors keep the leading zero
    return "NA" if value is None else f"{value:.2f}"


def number(row, field):
    # NA fields become None
    value = row[field]
    return None if value in ("", "NA") else float(value)


def thousands(value):
    # 24985 -> 24\\,985
    return f"{int(value):,}".replace(",", "\\,")


def d_math(d):
    # $D=10$k, the k stays upright
    return f"$D={int(d) // 1000}$k"


def seconds(row, field="total_ms"):
    # ms of the summary -> s with 2 decimals
    return f"{number(row, field) / 1000:.2f}"


def load_retrieval(results_dir):
    rows = list(csv.DictReader(open(results_dir / "summary-retrieval.csv", newline="")))
    # the options frozen after the tune phase: the only ones of the test set
    frozen = {(r["repr"], r["method"]): r["params"] for r in rows if r["set"] == SET}
    # (set, repr, method, D, C, matcher, group) -> row
    return {(r["set"], r["repr"], r["method"], r["D"], r["C"], r["matcher"], r["group"]): r
            for r in rows if r["params"] == frozen[(r["repr"], r["method"])]}


def load_fixed(results_dir):
    rows = list(csv.DictReader(open(results_dir / "summary-fixed.csv", newline="")))
    # (set, rho, tau, T, adaptive, matcher, group) -> row
    return {(r["set"], r["rho"], r["tau"], r["T"], r["adaptive"], r["matcher"], r["group"]): r
            for r in rows}


def load_record(path):
    # prepare.tsv: "key value" lines
    return dict(line.rstrip("\n").split("\t", 1) for line in open(path, encoding="utf-8"))


def write(out_dir, name, lines):
    # one generated file, \input by the report
    (out_dir / name).write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir / name}")


def retrieval(table, repr_, method, d, c, matcher, group="all"):
    # the summary row of one test run, matcher and group
    return table[(SET, repr_, method, d, c, matcher, group)]


def systems_table(table, prepare, out_dir):
    # the four systems, exact search, one new query: feature cost plus the three stage times
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Τα τέσσερα συστήματα στο test (Exact, "
             f"{d_math(MAIN_D)}, $C={MAIN_C}$). Χρόνοι ανά ερώτημα: $T_f$ η εξαγωγή SIFT και "
             "της αναπαράστασης (ms), $T_s$ η αναζήτηση (ms), $T_m$ το matching, $T_v$ το RANSAC "
             "και η ταξινόμηση, $T_{\\mathrm{tot}} = T_s + T_m + T_v$ και "
             "$T_{\\mathrm{new}} = T_f + T_{\\mathrm{tot}}$ για νέο ερώτημα (s).}",
             "\\label{tab:systems}", "\\scriptsize",
             "\\begin{tabular}{lllrrrrrrrrr}", "\\toprule",
             "Σύστ. & Αναπαρ. & Matcher & Recall@$C$ & mAP πριν & mAP μετά & $T_f$ (ms) & "
             "$T_s$ (ms) & $T_m$ (s) & $T_v$ (s) & $T_{\\mathrm{tot}}$ (s) & "
             "$T_{\\mathrm{new}}$ (s) \\\\", "\\midrule"]
    for name, repr_, matcher in SYSTEMS:
        row = retrieval(table, repr_, "exact", MAIN_D, MAIN_C, matcher)
        # a new query: SIFT and RootSIFT, then BoVW or DINO
        representation_ms = float(prepare["query_bovw_ms" if repr_ == "bovw" else "query_dino_ms"])
        feature_ms = float(prepare["query_features_ms"]) + representation_ms
        new_s = (feature_ms + number(row, "total_ms")) / 1000
        lines.append(" & ".join([
            name, REPR_NAMES[repr_], MATCHER_NAMES[matcher], fmt(number(row, "recall_C")),
            fmt(number(row, "mAP10_before")), fmt(number(row, "mAP10_after")),
            f"{feature_ms:.1f}", f"{number(row, 'search_ms'):.2f}", seconds(row, "match_ms"),
            seconds(row, "verify_ms"), seconds(row), f"{new_s:.2f}"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    write(out_dir, "tab_systems.tex", lines)


def index_table(table, out_dir):
    # every index and D, both representations side by side, C = 50
    columns = "Recall@$C$ & Overlap & mAP πριν & {} & {} & $T_s$ (ms)"
    distractors = retrieval(table, "bovw", "exact", "25000", MAIN_C, "classic")["distractors"]
    # the cells with queries that got fewer than C candidates
    short = [f"{REPR_NAMES[r['repr']]} {METHOD_NAMES[r['method']]} {D_NAMES[r['D']]} ({r['below_C']})"
             for r in table.values() if r["C"] == MAIN_C and r["matcher"] == "classic"
             and r["group"] == "all" and int(r["below_C"]) > 0]
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{Ευρετήρια και $D$ στο test ($C={MAIN_C}$). Overlap: συμφωνία με την "
             "εξαντλητική λίστα. mAP@10 πριν την επανακατάταξη και μετά από αυτήν, με κλασικό "
             "matcher και με LightGlue (A/B για BoVW, C/D για DINO). Για $D=25$k οι distractors "
             f"είναι {thousands(distractors)}. "
             f"Ερωτήματα με λιγότερους από $C$ υποψηφίους: {', '.join(short)}.}}",
             "\\label{tab:index}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llrrrrrr@{\\hspace{10pt}}rrrrrr}", "\\toprule",
             " & & \\multicolumn{6}{c}{BoVW} & \\multicolumn{6}{c}{DINO} \\\\",
             "\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}",
             "Μέθοδος & $D$ & " + columns.format("A", "B") + " & " +
             columns.format("C", "D") + " \\\\", "\\midrule"]
    for method in METHODS:
        for index, d in enumerate(D_VALUES):
            cells = [METHOD_NAMES[method] if index == 0 else "", D_NAMES[d]]
            for repr_ in REPRS:
                classic = retrieval(table, repr_, method, d, MAIN_C, "classic")
                lg = retrieval(table, repr_, method, d, MAIN_C, "lg")
                cells += [fmt(number(classic, "recall_C")), fmt(number(classic, "ann_overlap_C")),
                          fmt(number(classic, "mAP10_before")), fmt(number(classic, "mAP10_after")),
                          fmt(number(lg, "mAP10_after")), f"{number(classic, 'search_ms'):.2f}"]
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule" if method != METHODS[-1] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table*}"]
    write(out_dir, "tab_index.tex", lines)


def candidates_table(table, out_dir):
    # C in {20, 50, 100} at one D, every index
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{Επίδραση του $C$ στο test ({d_math(MAIN_D)}). "
             "mAP@10 μετά την επανακατάταξη και $T_{\\mathrm{tot}}$ (s) ανά ερώτημα, "
             "για τον κλασικό matcher και για το LightGlue.}",
             "\\label{tab:candidates}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llr rrrr@{\\hspace{10pt}}r rrrr}", "\\toprule",
             " & & \\multicolumn{5}{c}{BoVW} & \\multicolumn{5}{c}{DINO} \\\\",
             "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}"]
    lines.append("Μέθοδος & $C$ & " + " & ".join(
        ["Recall@$C$ & mAP A & mAP B & $T$ A & $T$ B", "Recall@$C$ & mAP C & mAP D & $T$ C & $T$ D"])
        + " \\\\")
    lines.append("\\midrule")
    for method in METHODS:
        for index, c in enumerate(C_VALUES):
            cells = [METHOD_NAMES[method] if index == 0 else "", c]
            for repr_ in REPRS:
                classic = retrieval(table, repr_, method, MAIN_D, c, "classic")
                lg = retrieval(table, repr_, method, MAIN_D, c, "lg")
                cells += [fmt(number(classic, "recall_C")), fmt(number(classic, "mAP10_after")),
                          fmt(number(lg, "mAP10_after")), seconds(classic), seconds(lg)]
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule" if method != METHODS[-1] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table*}"]
    write(out_dir, "tab_candidates.tex", lines)


def fixed_table(fixed, frozen, out_dir):
    # the 115 fixed pairs, both matchers, frozen matching setting
    rho, tau, t, adaptive = frozen
    # adaptive 0: every RANSAC run makes all T trials
    limit = "σταθερό" if adaptive == "0" else "προσαρμοστικό"
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Τα 115 ζεύγη $(I_1,I_j)$ ($\\rho={rho}$, $\\tau={tau}$, $T={t}$, "
             f"{limit} όριο δοκιμών). "
             "Gt, Est: μέσα κλάσματα των matches που συμφωνούν με την $H_{GT}$ και την εκτιμημένη $H$. "
             "CE: μέσο corner error (px). Succ: ποσοστό επιτυχίας ($<5$ px). "
             "Valid: ποσοστό έγκυρων $H$. $T_m$, $T_r$: χρόνοι ανά ζεύγος (ms).}",
             "\\label{tab:fixed}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{lllrrrrrrr}", "\\toprule",
             "Σύνολο & Ομάδα & Matcher & Gt & Est & CE & Succ & Valid & $T_m$ & $T_r$ \\\\",
             "\\midrule"]
    for set_name, groups in [("validation", ["all"]), ("test", GROUPS)]:
        for group in groups:
            for matcher in ["classic", "lg"]:
                row = fixed[(set_name, rho, tau, t, adaptive, matcher, group)]
                lines.append(" & ".join([
                    set_name, GROUP_NAMES[group], MATCHER_NAMES[matcher],
                    fmt(number(row, "mean_gt_fraction")), fmt(number(row, "mean_est_fraction")),
                    pixels(number(row, "mean_corner_px")), fmt(number(row, "success_rate")),
                    fmt(number(row, "valid_rate")), f"{number(row, 'match_ms'):.1f}",
                    f"{number(row, 'ransac_ms'):.1f}"]) + " \\\\")
        lines.append("\\midrule" if set_name == "validation" else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_fixed.tex", lines)


def rerank_table(table, fixed, frozen, out_dir):
    # the gain of the reranking against the success rate of the same matcher on the fixed pairs
    rho, tau, t, adaptive = frozen
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Επανακατάταξη και επιτυχία (test, Exact, {d_math(MAIN_D)}, "
             f"$C={MAIN_C}$). $\\Delta$: μεταβολή του mAP@10 από την επανακατάταξη. Succ, CE: "
             "ποσοστό επιτυχίας και μέσο corner error του ίδιου matcher στα 115 σταθερά ζεύγη "
             "της ίδιας ομάδας.}",
             "\\label{tab:rerank}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{llrrrrr}", "\\toprule",
             "Σύστ. & Ομάδα & mAP πριν & mAP μετά & $\\Delta$ & Succ & CE \\\\", "\\midrule"]
    for name, repr_, matcher in SYSTEMS:
        for index, group in enumerate(GROUPS):
            row = retrieval(table, repr_, "exact", MAIN_D, MAIN_C, matcher, group)
            pairs = fixed[(SET, rho, tau, t, adaptive, matcher, group)]
            before, after = number(row, "mAP10_before"), number(row, "mAP10_after")
            lines.append(" & ".join([
                name if index == 0 else "", GROUP_NAMES[group], fmt(before), fmt(after),
                delta(after - before), fmt(number(pairs, "success_rate")),
                pixels(number(pairs, "mean_corner_px"))]) + " \\\\")
        lines.append("\\midrule" if name != SYSTEMS[-1][0] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_rerank.tex", lines)


def cost_table(table, prepare, out_dir):
    # prepare stages once, the index build per method at the smallest and the largest D
    stages = [("extraction_s", "SIFT"), ("vocabulary_s", "Λεξιλόγιο"),
              ("encoding_s", "BoVW"), ("write_s", "I/O"), ("dino_s", "DINO"),
              ("total_s", "Σύνολο")]
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Κόστος του prepare (s) για {thousands(prepare['images'])} εικόνες, "
             f"{thousands(prepare['points'])} σημεία, {prepare['threads']} νήματα CPU, και "
             "κατασκευή του ευρετηρίου (s) για $D=1$k και $25$k.}",
             "\\label{tab:cost}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{" + "r" * len(stages) + "}", "\\toprule",
             " & ".join(name for _, name in stages) + " \\\\", "\\midrule",
             " & ".join(f"{float(prepare[key]):.1f}" for key, _ in stages) + " \\\\",
             "\\bottomrule", "\\end{tabular}", "\\vspace{4pt}",
             "\\begin{tabular}{lrrrr}", "\\toprule",
             " & \\multicolumn{2}{c}{BoVW} & \\multicolumn{2}{c}{DINO} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Μέθοδος & 1k & 25k & 1k & 25k \\\\", "\\midrule"]
    for method in METHODS:
        cells = [METHOD_NAMES[method]]
        for repr_ in REPRS:
            for d in ["1000", "25000"]:
                cells.append(f"{number(retrieval(table, repr_, method, d, MAIN_C, 'classic'), 'index_build_s'):.3f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_cost.tex", lines)


def matching_table(fixed, frozen, out_dir):
    # fixed validation pairs, one value changed at a time from the base
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Επιλογή των $\\rho$, $\\tau$, $T$ και adaptive στα 115 ζεύγη του validation, "
             "μία τιμή τη φορά από τη βάση $(0.8,3,2000,1)$. Succ, CE: ποσοστό επιτυχίας και μέσο "
             "corner error (px). $T_r$: χρόνος RANSAC ανά ζεύγος (ms). Με έντονα η επιλεγμένη "
             "ρύθμιση.}",
             "\\label{tab:matching}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{rrrrrrr@{\\hspace{8pt}}rrr}", "\\toprule",
             " & & & & \\multicolumn{3}{c}{Κλασικός} & \\multicolumn{3}{c}{LightGlue} \\\\",
             "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
             "$\\rho$ & $\\tau$ & $T$ & Ad. & Succ & CE & $T_r$ & Succ & CE & $T_r$ \\\\",
             "\\midrule"]
    # the base appears in several sweeps, listed once
    seen = set()
    for config in SWEEPS:
        if config in seen:
            continue
        seen.add(config)
        cells = list(config)
        for matcher in ["classic", "lg"]:
            row = fixed[("validation", *config, matcher, "all")]
            cells += [fmt(number(row, "success_rate")), pixels(number(row, "mean_corner_px")),
                      f"{number(row, 'ransac_ms'):.1f}"]
        # the selected setting in bold
        if config == frozen:
            cells = [f"\\textbf{{{cell}}}" for cell in cells]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_matching.tex", lines)


def time_figure(table, out_dir):
    # mAP@10 against the time per query, D and C fixed, one point per index
    lines = ["\\begin{figure}[t]", "\\centering", "\\begin{tikzpicture}",
             "\\begin{axis}[width=\\columnwidth, height=5.6cm, xmode=log,",
             "  xlabel={ms / ερώτημα}, ylabel={mAP@10}, ymin=0.4, ymax=1,",
             "  legend style={font=\\scriptsize, at={(0.5,1.04)}, anchor=south}, legend columns=3,",
             "  every axis plot/.append style={thick}]"]
    for name, repr_, matcher in SYSTEMS:
        points = " ".join(
            f"({number(row, 'total_ms'):.1f},{number(row, 'mAP10_after'):.4f})"
            for row in (retrieval(table, repr_, m, MAIN_D, MAIN_C, matcher) for m in METHODS))
        lines.append(f"\\addplot[only marks, {SYSTEM_STYLES[name]}] coordinates {{{points}}};")
        lines.append(f"\\addlegendentry{{{name}}}")
    # before the reranking only the retrieval time is spent
    for repr_ in REPRS:
        points = " ".join(
            f"({number(row, 'search_ms'):.3f},{number(row, 'mAP10_before'):.4f})"
            for row in (retrieval(table, repr_, m, MAIN_D, MAIN_C, "classic") for m in METHODS))
        lines.append(f"\\addplot[only marks, {REPR_COLORS[repr_]}, mark=o] coordinates {{{points}}};")
        lines.append(f"\\addlegendentry{{{REPR_NAMES[repr_]} πριν}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}",
              f"\\caption{{mAP@10 και χρόνος ανά ερώτημα στο test ({d_math(MAIN_D)}, "
              f"$C={MAIN_C}$), ένα σημείο ανά ευρετήριο. Τα κενά σημεία είναι η αναζήτηση "
              "πριν την επανακατάταξη.}",
              "\\label{fig:time}", "\\end{figure}"]
    write(out_dir, "fig_time.tex", lines)


def distractors_figure(table, out_dir):
    # mAP@10 before (dashed) and after (solid) the reranking against D, exact search, C = 50
    lines = ["\\begin{figure}[t]", "\\centering", "\\begin{tikzpicture}",
             "\\begin{axis}[width=\\columnwidth, height=5.2cm, xmode=log,",
             "  xtick={1000,5000,10000,24985}, xticklabels={1k,5k,10k,25k},",
             "  xlabel={$D$}, ylabel={mAP@10}, ymin=0.4, ymax=1,",
             "  legend style={font=\\scriptsize, at={(0.5,1.04)}, anchor=south}, legend columns=4,",
             "  every axis plot/.append style={thick}]"]

    # x: the distractors actually used, 24985 at D = 25000
    def coordinates(repr_, matcher, field):
        rows = [retrieval(table, repr_, "exact", d, MAIN_C, matcher) for d in D_VALUES]
        return " ".join(f"({row['distractors']},{number(row, field):.4f})" for row in rows)

    for name, repr_, matcher in SYSTEMS:
        lines.append(f"\\addplot[{SYSTEM_STYLES[name]}] coordinates "
                     f"{{{coordinates(repr_, matcher, 'mAP10_after')}}};")
        lines.append(f"\\addlegendentry{{{name}}}")
    # before the reranking both matchers share one list, so one line per representation
    for repr_ in REPRS:
        lines.append(f"\\addplot[{REPR_COLORS[repr_]}, dashed, forget plot] coordinates "
                     f"{{{coordinates(repr_, 'classic', 'mAP10_before')}}};")
    lines += ["\\end{axis}", "\\end{tikzpicture}",
              f"\\caption{{mAP@10 πριν (διακεκομμένες) και μετά (συνεχείς) την επανακατάταξη "
              f"συναρτήσει του $D$ (test, Exact, $C={MAIN_C}$).}}",
              "\\label{fig:distractors}", "\\end{figure}"]
    write(out_dir, "fig_distractors.tex", lines)


def main():
    results_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/project3")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "report/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    table = load_retrieval(results_dir)
    fixed = load_fixed(results_dir)
    prepare = load_record(results_dir / "prepare.tsv")
    # the matching setting of the test set is the frozen one
    (frozen,) = {(r[1], r[2], r[3], r[4]) for r in fixed if r[0] == SET}
    systems_table(table, prepare, out_dir)
    index_table(table, out_dir)
    candidates_table(table, out_dir)
    fixed_table(fixed, frozen, out_dir)
    rerank_table(table, fixed, frozen, out_dir)
    cost_table(table, prepare, out_dir)
    matching_table(fixed, frozen, out_dir)
    time_figure(table, out_dir)
    distractors_figure(table, out_dir)


if __name__ == "__main__":
    main()
