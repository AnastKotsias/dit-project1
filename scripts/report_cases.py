#!/usr/bin/env python3
# draws one success and one failure of a retrieval run, with the matches and the final inliers
# usage: scripts/report_cases.py [run_dir] [cache_dir] [out_dir] [matcher]
# default runs/test_bovw_exact_D10000_C50_rho0.8_tau5_T5000_adaptive0 cache report/generated lg
# needs Pillow (the venv of verify), reads the pairs of the run and the images of the cache
# writes <out_dir>/case_success.jpg, case_failure.jpg and fig_cases.tex
import math
import sys
from array import array
from pathlib import Path

from PIL import Image, ImageDraw

# success: corner error below this many pixels, as in the fixed pairs
SUCCESS_PX = 5.0
# floats per local.f32 row: x, y, scale, angle, 128 RootSIFT
ROW_FLOATS = 132
# white pixels between the two images
GAP = 16
# RGBA colors of the lines and quadrilaterals
OUTLIER = (230, 60, 60, 200)
INLIER = (40, 210, 70, 170)
ESTIMATED = (0, 200, 255, 255)
GROUND_TRUTH = (255, 220, 0, 255)
MATCHER_NAMES = {"classic": "κλασικός matcher", "lg": "LightGlue"}
SYSTEMS = {("bovw", "classic"): "A", ("bovw", "lg"): "B",
           ("dino", "classic"): "C", ("dino", "lg"): "D"}


def read_tsv(path):
    # every line split on TAB
    with open(path, encoding="utf-8") as file:
        return [line.rstrip("\n").split("\t") for line in file]


def read_images(cache_dir):
    # image_id -> (path, width, height, start, points)
    return {row[0]: (row[1], int(row[2]), int(row[3]), int(row[4]), int(row[5]))
            for row in read_tsv(cache_dir / "images.tsv")}


def read_points(cache_dir, image):
    # the (x, y) of every point of an image, from local.f32
    _, _, _, start, count = image
    values = array("f")
    with open(cache_dir / "local.f32", "rb") as file:
        # 4 bytes per float32
        file.seek(start * ROW_FLOATS * 4)
        values.fromfile(file, count * ROW_FLOATS)
    return [(values[i * ROW_FLOATS], values[i * ROW_FLOATS + 1]) for i in range(count)]


def read_homography(path):
    # H_1_j of HPatches: 9 numbers, row by row
    values = [float(v) for v in path.read_text().split()]
    return [values[0:3], values[3:6], values[6:9]]


def project(h, x, y):
    # pi(H [x y 1]^T) = (u / w, v / w)
    w = h[2][0] * x + h[2][1] * y + h[2][2]
    return ((h[0][0] * x + h[0][1] * y + h[0][2]) / w, (h[1][0] * x + h[1][1] * y + h[1][2]) / w)


def corners(width, height):
    # the corners a_i of the query image
    return [(0, 0), (width, 0), (width, height), (0, height)]


def corner_error(estimated, truth, width, height):
    # mean distance of the four projected corners of the query, in pixels of the target
    total = 0.0
    for x, y in corners(width, height):
        total += math.dist(project(estimated, x, y), project(truth, x, y))
    return total / 4


def load_cases(run_dir, matcher, images):
    # one dict per relevant pair of the results, in the order of the file
    results = read_tsv(run_dir / f"results-{matcher}.tsv")
    inliers = read_tsv(run_dir / f"inliers-{matcher}.tsv")
    cases = []
    # both files have one line per candidate, in the same order
    for result, line in zip(results, inliers):
        query, target = result[0], result[1]
        # relevant: the same sequence as the query
        if not target.startswith(query.split("/")[0] + "/"):
            continue
        path, width, height = images[query][:3]
        truth = read_homography(Path(path).parent / f"H_1_{target.split('/')[1]}")
        valid = result[5] == "1"
        # inliers line: query target L h11..h33 k0..kL-1
        estimated = [[float(v) for v in line[3 + 3 * r:6 + 3 * r]] for r in range(3)] if valid else None
        cases.append({"query": query, "target": target, "before": int(result[2]),
                      "after": int(result[3]), "matches": int(result[4]), "inliers": int(result[6]),
                      "median_px": result[7], "truth": truth, "estimated": estimated,
                      "inlier_positions": {int(k) for k in line[12:]},
                      "error": corner_error(estimated, truth, width, height) if valid else None})
    return cases


def choose(cases):
    # the success gained most ranks, the failure has the largest error, an invalid H counts as largest
    succeeded = [c for c in cases if c["error"] is not None and c["error"] < SUCCESS_PX]
    failed = [c for c in cases if c["error"] is None or c["error"] >= SUCCESS_PX]
    success = max(succeeded, key=lambda c: (c["before"] - c["after"], c["inliers"]))
    failure = max(failed, key=lambda c: math.inf if c["error"] is None else c["error"])
    return success, failure


def draw(case, run_dir, matcher, cache_dir, images, out_path):
    # query on the left, target on the right, matches between them
    query_image, target_image = images[case["query"]], images[case["target"]]
    left = Image.open(query_image[0]).convert("RGB")
    right = Image.open(target_image[0]).convert("RGB")
    offset = left.width + GAP
    canvas = Image.new("RGBA", (offset + right.width, max(left.height, right.height)), (255, 255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (offset, 0))
    # translucent lines, so dense matches stay readable
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(layer)
    query_points = read_points(cache_dir, query_image)
    target_points = read_points(cache_dir, target_image)
    # the matcher record of the pair: query target K ms i0 j0 ...
    record = next(row for row in read_tsv(run_dir / f"{matcher}.tsv")
                  if row[0] == case["query"] and row[1] == case["target"])
    indices = [int(v) for v in record[4:]]
    pairs = [(query_points[indices[2 * k]], target_points[indices[2 * k + 1]])
             for k in range(len(indices) // 2)]
    # the outliers first, so the inliers stay visible on top
    for inlier in (False, True):
        for k, ((x0, y0), (x1, y1)) in enumerate(pairs):
            if (k in case["inlier_positions"]) == inlier:
                pen.line([(x0, y0), (x1 + offset, y1)], fill=INLIER if inlier else OUTLIER, width=2)
    # the query borders projected with the known and the estimated homography
    for h, color in [(case["truth"], GROUND_TRUTH), (case["estimated"], ESTIMATED)]:
        if h is not None:
            quad = [project(h, x, y) for x, y in corners(query_image[1], query_image[2])]
            # into the right half of the canvas
            quad = [(x + offset, y) for x, y in quad]
            pen.line(quad + [quad[0]], fill=color, width=3)
    Image.alpha_composite(canvas, layer).convert("RGB").save(out_path, quality=88)


def describe(case):
    # the facts of the caption: ids, ranks before and after, matches, inliers, error
    name = f"{case['query']}\\,$\\to$\\,{case['target']}".replace("_", "\\_")
    error = "μη έγκυρη $H$" if case["error"] is None else f"corner error {case['error']:.1f} px"
    return (f"{name}, θέση {case['before']}$\\to${case['after']}, {case['matches']} matches, "
            f"{case['inliers']} τελικά inliers, {error}")


def main():
    default_run = "runs/test_bovw_exact_D10000_C50_rho0.8_tau5_T5000_adaptive0"
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else default_run)
    cache_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "cache")
    out_dir = Path(sys.argv[3] if len(sys.argv) > 3 else "report/generated")
    matcher = sys.argv[4] if len(sys.argv) > 4 else "lg"
    # the settings of the run, for the system letter and the caption
    record = dict(line.rstrip("\n").split("\t", 1) for line in open(run_dir / "run.tsv", encoding="utf-8"))
    system = SYSTEMS[(record["repr"], matcher)]
    out_dir.mkdir(parents=True, exist_ok=True)
    images = read_images(cache_dir)
    success, failure = choose(load_cases(run_dir, matcher, images))
    # one figure: success above, failure below
    lines = ["\\begin{figure}[t]", "\\centering"]
    for name, case in [("success", success), ("failure", failure)]:
        draw(case, run_dir, matcher, cache_dir, images, out_dir / f"case_{name}.jpg")
        print(f"wrote {out_dir / f'case_{name}.jpg'}: {case['query']} -> {case['target']}")
        lines += [f"\\includegraphics[width=\\columnwidth]{{generated/case_{name}.jpg}}", "\\par\\smallskip"]
    lines += [f"\\caption{{Σύστημα {system} ({record['repr'].upper() if record['repr'] == 'dino' else 'BoVW'}, "
              f"{MATCHER_NAMES[matcher]}, $D={int(record['D']) // 1000}$k, $C={record['C']}$, {record['set']}). "
              f"Πάνω, επιτυχία: {describe(success)}. Κάτω, αστοχία: {describe(failure)}. "
              "Πράσινες γραμμές: τελικά inliers, κόκκινες: οι υπόλοιπες αντιστοιχίσεις. "
              "Κυανό τετράπλευρο: η $I_1$ με την εκτιμημένη $H$, κίτρινο: με την $H_{GT}$.}",
              "\\label{fig:cases}", "\\end{figure}"]
    (out_dir / "fig_cases.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir / 'fig_cases.tex'}")


if __name__ == "__main__":
    main()
