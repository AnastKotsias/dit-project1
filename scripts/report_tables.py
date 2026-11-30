#!/usr/bin/env python3
# writes the LaTeX tables and pgfplots figures of the report from the verify results
# usage: scripts/report_tables.py [results_dir] [out_dir], default results/verify report/generated
# reads <results_dir>/summary.csv (scripts/collect_results.py) and the run outputs
import csv
import re
import statistics
import sys
from pathlib import Path

METHODS = ["exact", "lsh", "hypercube", "ivfflat", "ivfpq"]
METHOD_NAMES = {"exact": "Exact", "lsh": "LSH", "hypercube": "Hypercube",
                "ivfflat": "IVFFlat", "ivfpq": "IVFPQ"}
# one colour and mark per method, so before and after lines share the colour
METHOD_STYLES = {"exact": "blue, mark=*", "lsh": "red, mark=square*",
                 "hypercube": "brown!80!black, mark=triangle*", "ivfflat": "teal, mark=diamond*",
                 "ivfpq": "violet, mark=pentagon*"}
D_VALUES = ["1000", "5000", "10000", "25000"]
D_NAMES = {"1000": "1k", "5000": "5k", "10000": "10k", "25000": "25k"}
C_VALUES = ["20", "50", "100"]
# frozen configuration after validation
FROZEN = {"rho": "0.8", "tau": "5", "T": "5000", "adaptive": "0"}
# base of the one-at-a-time validation sweep
BASE = {"C": "50", "rho": "0.8", "tau": "3", "T": "2000", "adaptive": "1"}
# run whose relevant pairs are analysed in the cases table
CASES_RUN = {"set": "test", "method": "exact", "D": "10000", "C": "50", **FROZEN}
PAIR_LINE = re.compile(r"^Pair-([2-6])-(BeforeRank|AfterRank|Matches|Inliers|CornerErrorPx): (.*)$")


def fmt(value, digits=3):
    # rates as .913, as in the first report, 1.000 kept
    if value is None:
        return "NA"
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("0.") else text


def thousands(value):
    # 10000 -> 10\,000
    return f"{int(value):,}".replace(",", "\\,")


def pixels(value):
    # corner errors keep the leading zero
    return "NA" if value is None else f"{value:.2f}"


def number(row, field):
    # NA fields become None
    value = row[field]
    return None if value in ("", "NA") else float(value)


def seconds(row):
    return f"{number(row, 'AverageVerificationTimeMs') / 1000:.1f}"


def load_summary(results_dir):
    rows = list(csv.DictReader(open(results_dir / "summary.csv", newline="")))
    # (set, method, D, C, rho, tau, T, adaptive, group) -> row
    return {(r["set"], r["method"], r["D"], r["C"], r["rho"], r["tau"], r["T"],
             r["adaptive"], r["group"]): r for r in rows}


def get(summary, set_name, method, d, c, config, group="all"):
    return summary.get((set_name, method, d, c, config["rho"], config["tau"],
                        config["T"], config["adaptive"], group))


def run_path(results_dir, set_name, method, d, c, config):
    return results_dir / (f"{set_name}_{method}_D{d}_C{c}_rho{config['rho']}_tau{config['tau']}"
                          f"_T{config['T']}_adaptive{config['adaptive']}.txt")


def read_pairs(path):
    # one dict per relevant pair (query, j), '-' and NA become None
    pairs = {}
    query = None
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("Query: "):
            query = line[len("Query: "):]
            continue
        match = PAIR_LINE.match(line)
        if not match:
            continue
        j, field, value = match.groups()
        pair = pairs.setdefault((query, int(j)), {"query": query, "j": int(j)})
        pair[field] = None if value in ("-", "NA") else float(value)
    return list(pairs.values())


def mean_matches_inliers(path):
    # over the relevant pairs in TopC, S(I) = 0 on RANSAC failure
    retrieved = [p for p in read_pairs(path) if p["Matches"] is not None]
    if not retrieved:
        return None, None
    return (statistics.mean(p["Matches"] for p in retrieved),
            statistics.mean(p["Inliers"] for p in retrieved))


def write(out_dir, name, lines):
    (out_dir / name).write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir / name}")


def sweep_table(summary, results_dir, out_dir):
    # one parameter changed at a time from BASE, validation, exact, D = 10000
    varied = [("$\\rho$", "rho", ["0.7", "0.75", "0.8", "0.85"]),
              ("$\\tau$", "tau", ["1", "2", "3", "5"]),
              ("$T_{\\max}$, ad.", "T", ["500", "1000", "2000", "5000"]),
              ("$C$", "C", C_VALUES)]
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Μία παράμετρος τη φορά στο validation (Exact, $D=10\\,000$). "
             "Βάση: $C=50$, $\\rho=0.8$, $\\tau=3$, $T_{\\max}=2000$, adaptive. "
             "{\\normalfont (a)}: προσαρμοζόμενο όριο, {\\normalfont (f)}: σταθερό $T_{\\max}$. "
             "$\\bar M$, $\\bar S$: μέσα matches και τελικά inliers των σχετικών ζευγών της TopC.}",
             "\\label{tab:sweep}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
             "Παράμ. & Τιμή & mAP & $\\bar M$ & $\\bar S$ & Valid & Acc@1 & Acc@5 & CE & $T_v$ (s) \\\\",
             "\\midrule"]
    for label, key, values in varied:
        first = True
        for value in values:
            # Tmax with the adaptive limit and with all Tmax trials
            adaptives = ["1", "0"] if key == "T" else [BASE["adaptive"]]
            for adaptive in adaptives:
                config = {**BASE, key: value, "adaptive": adaptive}
                row = get(summary, "validation", "exact", "10000", config["C"], config)
                if row is None:
                    continue
                matches, inliers = mean_matches_inliers(
                    run_path(results_dir, "validation", "exact", "10000", config["C"], config))
                shown = f"{value} ({'a' if adaptive == '1' else 'f'})" if key == "T" else value
                lines.append(" & ".join([
                    label if first else "", shown,
                    fmt(number(row, "MeanAfterMAP@10")), f"{matches:.0f}", f"{inliers:.0f}",
                    fmt(number(row, "ValidHomographyRate")),
                    fmt(number(row, "AccurateHomographyRate1px")),
                    fmt(number(row, "AccurateHomographyRate5px")),
                    pixels(number(row, "MeanCornerErrorPx")), seconds(row)]) + " \\\\")
                first = False
        lines.append("\\midrule" if key != "C" else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_sweep.tex", lines)


def selection_table(summary, out_dir):
    # 12 combined configurations, adaptive 0, validation, exact, C = 50, both D
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Συνδυασμοί στο validation (Exact, $C=50$, χωρίς adaptive). "
             "Επιλέγεται το μεγαλύτερο μέσο Acc@5 των δύο $D$, μετά το μικρότερο CE.}",
             "\\label{tab:selection}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{rrrrrrrr}", "\\toprule",
             "$\\rho$ & $\\tau$ & $T_{\\max}$ & Acc@5 1k & Acc@5 10k & Acc@5 μ.ό. & CE & $T_v$ (s) \\\\",
             "\\midrule"]
    entries = []
    for rho in ["0.7", "0.75", "0.8"]:
        for tau in ["3", "5"]:
            for t in ["2000", "5000"]:
                config = {"rho": rho, "tau": tau, "T": t, "adaptive": "0"}
                small = get(summary, "validation", "exact", "1000", "50", config)
                large = get(summary, "validation", "exact", "10000", "50", config)
                if small is None or large is None:
                    continue
                acc = [number(small, "AccurateHomographyRate5px"),
                       number(large, "AccurateHomographyRate5px")]
                error = statistics.mean([number(small, "MeanCornerErrorPx"),
                                         number(large, "MeanCornerErrorPx")])
                time = statistics.mean([number(small, "AverageVerificationTimeMs"),
                                        number(large, "AverageVerificationTimeMs")]) / 1000
                entries.append((config, acc, statistics.mean(acc), error, time))
    # selection rule: mean acc5 descending, then mean corner error
    entries.sort(key=lambda e: (-e[2], e[3]))
    for config, acc, mean_acc, error, time in entries:
        cells = [config["rho"], config["tau"], config["T"], fmt(acc[0]), fmt(acc[1]),
                 fmt(mean_acc), f"{error:.2f}", f"{time:.1f}"]
        if all(config[k] == FROZEN[k] for k in ("rho", "tau", "T")):
            cells = [f"\\textbf{{{cell}}}" for cell in cells]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_selection.tex", lines)


def retrieval_table(summary, out_dir):
    # test, frozen configuration, every method, D and C
    lines = ["\\begin{table*}[t]", "\\centering",
             "\\caption{Ανάκτηση στο test πριν και μετά την επανακατάταξη "
             f"($\\rho={FROZEN['rho']}$, $\\tau={FROZEN['tau']}$, $T_{{\\max}}={FROZEN['T']}$). "
             "Η αρχική κατάταξη δεν εξαρτάται από το $C$. $<C$: queries με λιγότερους υποψηφίους, "
             "για $C=20/50/100$. Για 25k χρησιμοποιούνται 24\\,985 distractors.}",
             "\\label{tab:retrieval}", "\\scriptsize",
             "\\begin{tabular}{llrrrrrrrrrrrrl}", "\\toprule",
             " & & \\multicolumn{4}{c}{Recall@10} & \\multicolumn{4}{c}{mAP@10} & "
             "$T_c$ & \\multicolumn{3}{c}{$T_v$ (s)} & \\\\",
             "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){12-14}",
             "Μέθοδος & $D$ & πριν & 20 & 50 & 100 & πριν & 20 & 50 & 100 & (ms) & 20 & 50 & 100 & $<C$ \\\\",
             "\\midrule"]
    for method in METHODS:
        for index, d in enumerate(D_VALUES):
            rows = [get(summary, "test", method, d, c, FROZEN) for c in C_VALUES]
            if any(row is None for row in rows):
                continue
            cells = [METHOD_NAMES[method] if index == 0 else "", D_NAMES[d],
                     fmt(number(rows[1], "MeanBeforeRecall@10"))]
            cells += [fmt(number(row, "MeanAfterRecall@10")) for row in rows]
            cells.append(fmt(number(rows[1], "MeanBeforeMAP@10")))
            cells += [fmt(number(row, "MeanAfterMAP@10")) for row in rows]
            cells.append(f"{number(rows[1], 'AverageCandidateTimeMs'):.1f}")
            cells += [seconds(row) for row in rows]
            cells.append("/".join(row["QueriesBelowC"] for row in rows))
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule" if method != METHODS[-1] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table*}"]
    write(out_dir, "tab_retrieval.tex", lines)


def homography_table(summary, out_dir, set_name):
    # valid rate, accurate rate at 5 px and mean corner error for every method, D and C
    set_label = "validation" if set_name == "validation" else "test"
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{Ακρίβεια ομογραφίας στο {set_label}: ποσοστό έγκυρων και επιτυχών "
             "($E_{\\mathrm{corner}}<5$ px) εκτιμήσεων στα 115 σχετικά ζεύγη και μέσο corner "
             "error (px) των έγκυρων.}",
             f"\\label{{tab:homography-{set_name}}}", "\\scriptsize",
             "\\begin{tabular}{llrrrrrrrrr}", "\\toprule",
             " & & \\multicolumn{3}{c}{$C=20$} & \\multicolumn{3}{c}{$C=50$} & "
             "\\multicolumn{3}{c}{$C=100$} \\\\",
             "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
             "Μέθοδος & $D$ & Valid & Acc@5 & CE & Valid & Acc@5 & CE & Valid & Acc@5 & CE \\\\",
             "\\midrule"]
    for method in METHODS:
        for index, d in enumerate(D_VALUES):
            rows = [get(summary, set_name, method, d, c, FROZEN) for c in C_VALUES]
            if any(row is None for row in rows):
                continue
            cells = [METHOD_NAMES[method] if index == 0 else "", D_NAMES[d]]
            for row in rows:
                cells += [fmt(number(row, "ValidHomographyRate")),
                          fmt(number(row, "AccurateHomographyRate5px")),
                          pixels(number(row, "MeanCornerErrorPx"))]
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\midrule" if method != METHODS[-1] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table*}"]
    write(out_dir, f"tab_homography_{set_name}.tex", lines)


def groups_table(summary, out_dir):
    # illumination and viewpoint, test, exact, C = 50, every D
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Illumination (11 queries) και viewpoint (12 queries) στο test "
             "(Exact, $C=50$). CE: μέσο και διάμεσο corner error (px).}",
             "\\label{tab:groups}", "\\scriptsize", "\\setlength{\\tabcolsep}{2.5pt}",
             "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
             "$D$ & Ομάδα & mAP πριν & mAP μετά & Valid & Acc@1 & Acc@3 & Acc@5 & CE & CE$_{50}$ \\\\",
             "\\midrule"]
    names = {"all": "Όλα", "illumination": "Illum.", "viewpoint": "View."}
    for d in D_VALUES:
        for index, group in enumerate(["all", "illumination", "viewpoint"]):
            row = get(summary, "test", "exact", d, "50", FROZEN, group)
            if row is None:
                continue
            lines.append(" & ".join([
                D_NAMES[d] if index == 0 else "", names[group],
                fmt(number(row, "MeanBeforeMAP@10")), fmt(number(row, "MeanAfterMAP@10")),
                fmt(number(row, "ValidHomographyRate")),
                fmt(number(row, "AccurateHomographyRate1px")),
                fmt(number(row, "AccurateHomographyRate3px")),
                fmt(number(row, "AccurateHomographyRate5px")),
                pixels(number(row, "MeanCornerErrorPx")),
                pixels(number(row, "MedianCornerErrorPx"))]) + " \\\\")
        lines.append("\\midrule" if d != D_VALUES[-1] else "\\bottomrule")
    lines += ["\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_groups.tex", lines)


def cases_table(results_dir, out_dir, worst=6):
    # outcome of every relevant pair of one run, then the valid pairs with the largest error
    config = {k: CASES_RUN[k] for k in ("rho", "tau", "T", "adaptive")}
    pairs = read_pairs(run_path(results_dir, CASES_RUN["set"], CASES_RUN["method"],
                                CASES_RUN["D"], CASES_RUN["C"], config))
    outside = [p for p in pairs if p["BeforeRank"] is None]
    retrieved = [p for p in pairs if p["BeforeRank"] is not None]
    failed = [p for p in retrieved if p["CornerErrorPx"] is None]
    valid = [p for p in retrieved if p["CornerErrorPx"] is not None]
    accurate = [p for p in valid if p["CornerErrorPx"] < 5.0]
    # relevant images that reranking moved into the first 10
    promoted = [p for p in retrieved if p["BeforeRank"] > 10 and p["AfterRank"] <= 10]
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Έκβαση των {len(pairs)} σχετικών ζευγών στο test "
             f"(Exact, $D={thousands(CASES_RUN['D'])}$, $C={CASES_RUN['C']}$) και τα έγκυρα ζεύγη με "
             "το μεγαλύτερο corner error. $M$: matches, $S$: τελικά inliers.}",
             "\\label{tab:cases}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lr}", "\\toprule", "Έκβαση & Ζεύγη \\\\", "\\midrule",
             f"Επιτυχής ($E<5$ px) & {len(accurate)} \\\\",
             f"Έγκυρη, $E\\geq 5$ px & {len(valid) - len(accurate)} \\\\",
             f"Αποτυχία RANSAC μέσα στην TopC & {len(failed)} \\\\",
             f"Εκτός TopC & {len(outside)} \\\\", "\\midrule",
             f"Από θέση $>10$ στις πρώτες 10 & {len(promoted)} \\\\",
             "\\bottomrule", "\\end{tabular}", "\\vspace{4pt}",
             "\\begin{tabular}{lrrrrr}", "\\toprule",
             "Ζεύγος & Πριν & Μετά & $M$ & $S$ & $E$ (px) \\\\", "\\midrule"]
    for p in sorted(valid, key=lambda p: -p["CornerErrorPx"])[:worst]:
        name = p["query"].replace("_", "\\_")
        lines.append(f"{name}/{p['j']} & {p['BeforeRank']:.0f} & {p['AfterRank']:.0f} & "
                     f"{p['Matches']:.0f} & {p['Inliers']:.0f} & {p['CornerErrorPx']:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write(out_dir, "tab_cases.tex", lines)


def map_figure(summary, out_dir):
    # mAP@10 before (dashed) and after (solid) reranking against D, test, C = 50
    lines = ["\\begin{figure}[t]", "\\centering", "\\begin{tikzpicture}",
             "\\begin{axis}[width=\\columnwidth, height=5.2cm, xmode=log,",
             "  xtick={1000,5000,10000,24985}, xticklabels={1k,5k,10k,25k},",
             "  xlabel={$D$}, ylabel={mAP@10}, ymin=0.2, ymax=1,",
             "  legend style={font=\\scriptsize, at={(0.5,1.08)}, anchor=south}, legend columns=5,",
             "  every axis plot/.append style={thick}]"]
    for method in METHODS:
        rows = [get(summary, "test", method, d, "50", FROZEN) for d in D_VALUES]
        if any(row is None for row in rows):
            continue
        after = " ".join(f"({row['distractors']},{number(row, 'MeanAfterMAP@10'):.4f})" for row in rows)
        before = " ".join(f"({row['distractors']},{number(row, 'MeanBeforeMAP@10'):.4f})" for row in rows)
        lines.append(f"\\addplot[{METHOD_STYLES[method]}] coordinates {{{after}}};")
        lines.append(f"\\addlegendentry{{{METHOD_NAMES[method]}}}")
        lines.append(f"\\addplot[{METHOD_STYLES[method].split(',')[0]}, dashed, forget plot] coordinates {{{before}}};")
    lines += ["\\end{axis}", "\\end{tikzpicture}",
              "\\caption{mAP@10 πριν (διακεκομμένες) και μετά (συνεχείς) την επανακατάταξη "
              "συναρτήσει του $D$ (test, $C=50$).}",
              "\\label{fig:map}", "\\end{figure}"]
    write(out_dir, "fig_map.tex", lines)


def time_figure(summary, out_dir, d="10000"):
    # T_verify against C, test, every method
    lines = ["\\begin{figure}[t]", "\\centering", "\\begin{tikzpicture}",
             "\\begin{axis}[width=\\columnwidth, height=5cm, xtick={20,50,100},",
             "  xlabel={$C$}, ylabel={$T_{\\mathrm{verify}}$ (s/query)}, ymin=0,",
             "  legend style={font=\\scriptsize, at={(0.98,0.02)}, anchor=south east},",
             "  every axis plot/.append style={thick}]"]
    for method in METHODS:
        rows = [get(summary, "test", method, d, c, FROZEN) for c in C_VALUES]
        if any(row is None for row in rows):
            continue
        points = " ".join(f"({c},{number(row, 'AverageVerificationTimeMs') / 1000:.2f})"
                          for c, row in zip(C_VALUES, rows))
        lines.append(f"\\addplot[{METHOD_STYLES[method]}] coordinates {{{points}}};")
        lines.append(f"\\addlegendentry{{{METHOD_NAMES[method]}}}")
    lines += ["\\end{axis}", "\\end{tikzpicture}",
              f"\\caption{{Χρόνος επαλήθευσης ανά query συναρτήσει του $C$ (test, $D={d}$).}}",
              "\\label{fig:time}", "\\end{figure}"]
    write(out_dir, "fig_time.tex", lines)


def main():
    results_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/verify")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "report/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = load_summary(results_dir)
    sweep_table(summary, results_dir, out_dir)
    selection_table(summary, out_dir)
    retrieval_table(summary, out_dir)
    homography_table(summary, out_dir, "validation")
    homography_table(summary, out_dir, "test")
    groups_table(summary, out_dir)
    cases_table(results_dir, out_dir)
    map_figure(summary, out_dir)
    time_figure(summary, out_dir)


if __name__ == "__main__":
    main()
