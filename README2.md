# Geometric Verification and Reranking with SIFT and RANSAC

Second programming assignment of *Software Development for Algorithmic
Problems* (K23γ, winter semester 2026–27). It extends the first assignment
([README.md](README.md)).

A BoVW vector records which visual words appear in an image, but not where.
Two unrelated images with similar textures can therefore get similar vectors.
Here the first `C` images returned by a search method of the first assignment
are checked geometrically:

1. the SIFT descriptors of the query and of each candidate are matched with
   the Lowe ratio test;
2. a homography between the two images is estimated with normalized DLT
   inside RANSAC;
3. the candidates are reranked by the number of matches consistent with that
   homography (inliers).

The data, the split, the vocabulary, the BoVW vectors and the five search
methods are those of the first assignment. The new program is `verify`;
`search` is unchanged.

## Contents

1. [Requirements and build](#1-requirements-and-build)
2. [Usage](#2-usage)
3. [Source files](#3-source-files)
4. [Method and design decisions](#4-method-and-design-decisions)
5. [Experimental study](#5-experimental-study)
6. [Pseudocode](#6-pseudocode)

## 1. Requirements and build

The requirements of the first assignment, plus Eigen:

- Linux, a C++20 compiler, CMake ≥ 3.20, `make`
- OpenCV ≥ 4.4 (`core`, `imgcodecs`, `features2d`); OpenMP is optional
- Eigen ≥ 3.3, header-only (`sudo apt install libeigen3-dev`)

```bash
make         # Release build in build/, creates the ./search and ./verify links
make test    # builds and runs the unit tests (no image data needed)
make clean
```

Developed with GCC 11.4, CMake 3.22, OpenCV 4.5.4 and Eigen 3.4.0.

**Library use.**

- OpenCV only reads images (`cv::imread`) and extracts SIFT keypoints and
  descriptors (`cv::SIFT::detectAndCompute`).
- Eigen is used, in [src/geometry/homography.cpp](src/geometry/homography.cpp),
  for the SVD of the DLT matrix and of the final 3×3 homography, the product
  `T′⁻¹ Hn T`, and the check that every element of `H` is finite.
- Our own code does everything else: descriptor matching, the Lowe test, the
  DLT matrix, the normalization matrices, the degeneracy and numerical checks,
  RANSAC, the refit, reranking and evaluation. `cv::findHomography`,
  `cv::BFMatcher` and similar routines are not used.

**Parallelism.** Only SIFT extraction runs in parallel with OpenMP (vocabulary
and BoVW preprocessing, local features for verification). Candidate search,
matching, RANSAC and reranking run on one thread, so their times are
comparable.

## 2. Usage

`verify` accepts every option of `search` ([README.md §2](README.md#2-usage))
with the same meaning, plus six of its own:

```bash
./verify -hp <hpatches_dir> -mir <mirflickr_dir> -split split.txt \
         -vocab <K> -S <S> -D <D> -set <validation|test> -o <output_file> \
         -<method> [method options] \
         [-C <int>] [-rho <double>] [-tau <double>] [-T <int>] [-p <double>] \
         [-adaptive <0|1>] [-cache <dir>] -seed <seed>
```

Example:

```bash
./verify -hp data/hpatches-sequences-release -mir data/mirflickr \
         -split split.txt -vocab 256 -S 500 -D 10000 \
         -set validation -ivfflat -kclusters 6 -nprobe 2 \
         -C 50 -rho 0.8 -tau 5 -T 5000 -p 0.99 -adaptive 0 \
         -seed 1 -o results.txt
```

| Option | Meaning | Allowed values | Default |
|---|---|---|---|
| `-C <int>` | candidates `TopC(Q)` verified per query | ≥ 10 | `50` |
| `-rho <double>` | Lowe ratio: a match is kept when `d1 < ρ·d2` | `0 < ρ < 1` | `0.8` |
| `-tau <double>` | inlier threshold in pixels: `e_i(H) < τ` | `> 0` | `3` |
| `-T <int>` | maximum number of RANSAC trials `Tmax` | `> 0` | `2000` |
| `-p <double>` | confidence of the adaptive trial limit | `0 < p < 1` | `0.99` |
| `-adaptive <0\|1>` | lower the trial limit as better hypotheses are found | `0`, `1` | `1` |

- `-kclusters` has no default in `verify`: it must be given with `-ivfflat`
  and `-ivfpq`.
- `-experiment` is rejected; each `verify` call is one run.
- `-seed` also seeds RANSAC. `-cache` works as in `search`
  ([README.md §4.7](README.md#47-reproducibility)).
- All options are checked before any image is read.

### Output

The file starts with the method name, followed by one block per query and the
summary over all queries. Values have four decimals; times are in
milliseconds.

```text
IVFFLAT
Query: v_bird
Candidates: 50
Before-Rank-1: v_bird/2
...
Before-Rank-10: im4021.jpg
After-Rank-1: v_bird/3
After-Inliers-1: 812
After-MedianError-1: 0.6123
...
After-Rank-10: im77.jpg
After-Inliers-10: 0
After-MedianError-10: NA
Before-Recall@5: 0.4000   ...   After-AP@10: 0.8000
CandidateTimeMs, VerificationTimeMs, TotalTimeMs          (extra: times of this query)
MatchCount-Recall@5, -Recall@10, -AP@10                   (extra: ranking by Lowe matches)
Pair-j-BeforeRank, -AfterRank, -Matches, -Inliers, -CornerErrorPx, j = 2..6
                                                          (extra: the relevant pairs)
...
MeanBeforeRecall@5 ... MeanAfterMAP@10
AverageCandidateTimeMs, AverageVerificationTimeMs, AverageTotalTimeMs
ValidHomographyRate, AccurateHomographyRate5px, MeanCornerErrorPx
AccurateHomographyRate1px, AccurateHomographyRate3px      (extra)
MeanMatchCountRecall@5 ... MeanMatchCountMAP@10           (extra)
QueriesBelowC
Illumination-...  /  Viewpoint-...                        (the summary for i_ and v_ sequences)
```

- The extra lines always come after the standard fields of the block or the
  summary, so the standard fields keep their order.
- A rank that a short `TopC(Q)` does not fill is printed as `-`. Recall and AP
  still divide by 5.
- A candidate without a valid homography has `After-Inliers` 0 and
  `After-MedianError` `NA`. `MeanCornerErrorPx` is `NA` when no relevant pair
  has a valid estimate. A missing error is never printed as 0.
- `QueriesBelowC` counts the queries whose method returned fewer than `C`
  candidates.

## 3. Source files

The full tree is in [README.md §3](README.md#3-source-files). Modules added for
`verify`:

| File (header in `include/`, source in `src/`) | Contents |
|---|---|
| `geometry/local_features` | SIFT keypoint coordinates and descriptors in the same row order, image size |
| `geometry/descriptor_matching` | two nearest neighbours per query descriptor, Lowe test |
| `geometry/homography` | normalized DLT, degeneracy and invertibility checks, checked projection |
| `geometry/geometric_verification` | RANSAC with refit, verification of `TopC(Q)`, reranking, match-count ranking |
| `evaluation/geometric_evaluation` | HPatches ground truth, corner error, relevant pairs, per-query and summary metrics |
| `evaluation/verification_output` | the output file of `verify` |
| `data/pipeline` (`LocalFeatureStore`) | extracts the local features of each image once, in parallel, outside the timers |
| `app/command_line` (`parse_verify_args`) | the options of `verify` on top of the `search` parser |
| `app/search_setup` | vocabulary, BoVW database and queries, shared by `search` and `verify` |
| `search/*` (`candidates`) | the first `C` candidates of each method with their original rank |
| `src/verify_main.cpp` | the `verify` program |

The HPatches ground truth is read only in `evaluation/`, after both timed
stages of a query. Verification never sees it.

## 4. Method and design decisions

### 4.1 Data flow

```text
 vocabulary, BoVW database and queries, index          (as in search)
                         │
     query Q = I1        │ candidates(Q, C)                           ── T_candidates
         │               ▼
         │            TopC(Q) ─► SIFT of candidates not yet extracted (kept for later queries)
         ▼               │
 SIFT keypoints of Q     ▼
         └─────► for each I in TopC(Q):                               ┐
                     match_sift(Q, I, ρ)                  ─► M matches
                     estimate_ransac(matches, τ, Tmax, p) ─► H, inliers, median error | failure
                 rerank: inliers ↓, median error ↑, original rank ↑   ┘ ── T_verify
                         │
                         ▼
 first 10 before / after, Recall, AP, corner error against H_1→j^GT ─► output file
```

### 4.2 Local features and matching

- **Features.** `cv::SIFT::create()` with default parameters keeps every
  keypoint, and RANSAC uses all descriptors of both images (`-S` limits only
  the sample of the vocabulary). A point is the keypoint's position in pixels
  of the full-size image, with `(0,0)` at the center of the top-left pixel.
- **Byte storage.** OpenCV returns SIFT values as `float`, but each is a whole
  number in 0…255. They are stored as bytes, and extraction throws if a value
  cannot be stored exactly. Squared distances are summed in `int32`: the
  largest is 128·255² = 8,323,200, so the sum is exact and cannot overflow.
  The loop has no early exit, so the compiler vectorizes it.
- **Feature store.** Query features are extracted before the first query.
  Candidate features are extracted the first time an image enters some
  `TopC(Q)` and are kept, so every image is read once, outside the timers.
- **Two nearest neighbours.** For each query descriptor `d_i`, all candidate
  descriptors are scanned for the two smallest distances `d1 ≤ d2`. The
  matches map query points to candidate points, the same direction as the
  ground truth `H_1→j`.
- **Lowe test.** The nearest neighbour is accepted when `d1 < ρ·d2`: it must be
  clearly closer than the second one, or the match is ambiguous. On squared
  distances this is `D1 < ρ²·D2`, compared in `double` with a strict `<`, so
  an exact tie is rejected. `D2 = 0` is rejected, and a candidate with fewer
  than two descriptors gives no matches.
- **No cross-check.** Several query descriptors may match the same candidate
  keypoint; RANSAC decides which matches fit one homography.

### 4.3 Homography and normalized DLT

Two views of a planar surface are related by a homography: for matching points
`p = (x, y)` and `p′ = (u, v)`, `p̃′ ∼ H·p̃` with `H ∈ R³ˣ³` defined up to a
nonzero scale (8 degrees of freedom). The projection is
`π(a, b, c) = (a/c, b/c)`, `c ≠ 0`.

From `p̃′ × H·p̃ = 0`, each correspondence gives two linear equations in the
nine elements `h` of `H`:

```text
[ −x  −y  −1   0   0   0   ux  uy  u ]
[  0   0   0  −x  −y  −1   vx  vy  v ]  · h = 0
```

`estimate_homography` solves them for `k ≥ 4` correspondences:

1. **Normalization.** For each image separately, the centroid of the points is
   moved to the origin and the points are scaled by `s = √2 / d̄`, where `d̄`
   is their mean distance from the centroid. This gives `T` (query) and `T′`
   (candidate), and keeps the entries of `A` of similar magnitude. A mean
   distance below `1e-8` px is rejected, since `s` would be unreliable.
2. **DLT matrix.** `A ∈ R²ᵏˣ⁹` from the normalized points.
3. **SVD.** `h = argmin ‖A·h‖₂` subject to `‖h‖₂ = 1` is the right singular
   vector of the smallest singular value. `Eigen::JacobiSVD` is applied to `A`
   itself (not `AᵀA`, which squares its condition number) with the **full**
   `V`: for `k = 4`, `A` is 8×9 and a thin `V` lacks the ninth column. `h` is
   the last column of `V`, reshaped row by row into `Hn`.
4. **Denormalization.** `H = T′⁻¹ · Hn · T`.
5. **Validity.** Every element of `H` is finite, and `H` is numerically
   invertible: its singular values satisfy `σ1 > 0` and `σ3/σ1 > 1e-12`.
   The ratio does not depend on the arbitrary scale of `H`, unlike `det H`,
   which scales with `λ³`.
6. **Projection.** For `H·p̃ = (a, b, c)`, `π` is applied only if
   `|c| > 1e-12 · ‖H₃‖₂ · ‖p̃‖₂` (`H₃` is the third row of `H`) and the result is
   finite. Otherwise the point projects to infinity and its error is `+∞`, so
   it is never an inlier.

All geometry is computed in `double`.

### 4.4 Degeneracy checks

Four correspondences determine `H` only if they are in general position.
Every **minimal sample** is checked in **both** images before the DLT:

- **Repeated points:** two points closer than `1e-5` px.
- **Collinear triples:** for each triple `a, b, c`,
  `η = |(b − a) × (c − a)| / L²`, where `L` is the longest side. The sample is
  rejected if `L = 0` or `η < 1e-4`. Dividing by `L²` makes `η` independent of
  the image scale.

The refit does not repeat these checks: its inliers contain a non-degenerate
sample, so `A` keeps rank 8, and repeated inlier points only repeat rows of
`A`.

The **final inliers** are checked once more. Without a cross-check, many query
descriptors of an unrelated image can match one "hub" keypoint of the
candidate. The refit can then map the whole query onto one or two points, so
almost every match becomes an inlier, and such an `H` still passes
`σ3/σ1 > 1e-12`. The final inliers must therefore contain at least four
distinct points in each image that do not all lie on one line (same
thresholds as above); otherwise verification fails.

### 4.5 RANSAC

`estimate_homography_ransac`:

1. With fewer than four matches, verification fails.
2. Each trial draws four **distinct** matches uniformly (`std::mt19937_64`,
   seeded from `-seed` and re-seeded for every candidate). A pair `(Q, I)`
   therefore gives the same result whatever its position in `TopC(Q)`, the
   value of `C` or the method that retrieved it.
3. A degenerate sample or an invalid `H` is skipped but counts as a trial.
4. Each hypothesis is scored on all `M` matches with the reprojection error
   `e_i(H) = ‖p′_i − π(H·p̃_i)‖₂`; the inliers are `{i : e_i(H) < τ}`.
5. A hypothesis replaces the best one if it has more inliers, or as many with a
   smaller median inlier error.
6. **Refit.** With `m = |I_best| ≥ 4`, `H` is re-estimated by normalized DLT
   from those `m` correspondences only, with new `T` and `T′` (`A ∈ R²ᵐˣ⁹`, a
   least-squares solution). The errors of all `M` matches are recomputed with
   the refit `H`, giving the final inliers and their median error.
7. **Failure.** No valid hypothesis, fewer than four inliers, an invalid refit,
   or final inliers that fail §4.4. A failed candidate has no homography.

**Number of trials.** If a fraction `w` of the matches are inliers, a sample
of four is all-inlier with probability `w⁴`, and at least one of `T` samples
is all-inlier with probability `p = 1 − (1 − w⁴)^T`. Hence
`T ≥ log(1−p) / log(1−w⁴)`. With `-adaptive 1` the limit starts at `Tmax`,
and after each improvement, with `ŵ = m / M`:

```text
T_limit ← min(T_limit, ⌈log(1−p) / log(1−ŵ⁴)⌉)
```

- Both logarithms use `log1p`, which stays accurate when `ŵ⁴` is tiny.
- `ŵ = 0` leaves the limit unchanged; `ŵ = 1` stops the trials, since every
  match is already an inlier.
- With `-adaptive 0` all `Tmax` trials run.

### 4.6 Reranking

The candidates of `TopC(Q)` are sorted by:

1. number of final inliers `S(I)`, descending;
2. median inlier error, ascending;
3. original rank, ascending.

A failed candidate has `S(I) = 0` and an infinite median error, so failed
candidates come after all verified ones and keep their original order. The
first 10 form the new result.

Reranking only reorders `TopC(Q)`, so it cannot recover a relevant image that
the search missed: `Recall@10 after ≤ Recall@C before`.

For comparison, the same candidates are also ranked by the number of Lowe
matches alone (ties by original rank), outside the timer. These are the
`MatchCount-` lines.

### 4.7 Evaluation

- **Retrieval.** Recall@5, Recall@10 and AP@10 are those of the first
  assignment ([README.md §4.6](README.md#46-evaluation-and-timing)), before
  (first 10 of `TopC(Q)`) and after reranking, always dividing by the 5
  relevant images.
- **Corner error.** For a relevant pair `(I1, Ij)`, `j = 2..6`, with a valid
  estimate `Ĥ`:
  `E_corner = (1/4) Σ_i ‖π(Ĥ·ã_i) − π(H_1→j^GT·ã_i)‖₂`, in pixels of `Ij`.
  The corners `a_i` are the centers of the corner pixels of `I1`: `(0,0)`,
  `(w−1,0)`, `(w−1,h−1)`, `(0,h−1)`. `H_1→j^GT` is read from
  `<hp>/<sequence>/H_1_j`.
- **Valid and accurate estimates.** An estimate is valid if verification
  succeeded (§4.3–4.5) and the four corners project to finite points. It is
  accurate at `N` px if `E_corner < N`, `N ∈ {1, 3, 5}`.
- **Rates.** `ValidHomographyRate` and `AccurateHomographyRateNpx` divide by
  all `5·|Q|` relevant pairs (115 per set). A pair outside `TopC(Q)` or with a
  failed verification counts as invalid and inaccurate and gets no corner
  error. `MeanCornerErrorPx` averages the valid pairs only.

### 4.8 Timing

Times are measured with `std::chrono::steady_clock`, in milliseconds per
query:

- `T_candidates`: one `candidates(Q, C)` call on the index of the first
  assignment;
- `T_verify`: matching, the Lowe test, RANSAC with refit, and reranking of all
  returned candidates;
- `T_total = T_candidates + T_verify`.

Image reading, SIFT extraction, vocabulary training, BoVW and index
construction and the evaluation are not timed.

Brute-force matching takes about 99% of `T_verify`: an HPatches pair has a few
thousand descriptors per image, so one candidate needs millions of
128-dimensional distances, while RANSAC takes a few milliseconds. In our runs
`T_verify` is about 10–18 s per query at `C = 50`, against at most a few
milliseconds for `T_candidates`.

### 4.9 Reproducibility and tests

Every random choice derives from `-seed`: vocabulary sampling and k-means, the
index, and RANSAC. A rerun with the same options gives the same output except
the time lines.

`make test` runs the unit tests ([tests/unit_tests.cpp](tests/unit_tests.cpp)).
For `verify` they cover:

- **local features:** keypoint/descriptor alignment, the image size, byte
  storage against OpenCV's values, extraction once per image, the cache files;
- **matching:** `ρ` against `ρ²`, ties, fewer than two descriptors, the
  largest distance;
- **DLT:** the identity and the translation `(x, y) ↦ (x + 20, y + 10)`, a
  refit with collinear and repeated inliers, a non-invertible estimate, a
  zero normalization distance, projection near infinity;
- **degeneracy:** repeated points, collinear and near-collinear triples in
  one image, final inliers collapsed onto a few candidate points;
- **RANSAC:** five correct matches of the translation plus two wrong ones,
  all-collinear matches, same seed → same result;
- **verification and reranking:** matching and RANSAC of a `TopC` list,
  tie-breaks, failed candidates, the match-count ranking;
- **evaluation and output:** ground-truth parsing, corner error, relevant
  pairs outside `TopC` or below rank 10, rates, `NA` and `-`;
- **command line:** defaults and rejected values of the `verify` options.

## 5. Experimental study

The results and their discussion are in the report,
[report/report2.pdf](report/report2.pdf). All runs are made by
[`scripts/verify_experiments.sh`](scripts/verify_experiments.sh)
(`validation`, `validation-grid` or `test`), and
[`scripts/collect_results.py`](scripts/collect_results.py) collects their
summaries into [results/verify/summary.md](results/verify/summary.md) and
`summary.csv`. [`scripts/report_tables.py`](scripts/report_tables.py) turns
`summary.csv` and the run outputs into the LaTeX tables and figures of the
report, in `report/generated/` (generated, not tracked). All runs use
`-vocab 256 -S 500 -seed 1` and `p = 0.99`. Each method uses its parameters
selected on validation in the first assignment:

| Method | Parameters |
|---|---|
| LSH | `-k 4 -L 7 -w 0.1` |
| Hypercube | `-kproj 10 -M 2000 -w 0.05 -probes 40` |
| IVFFlat | `-kclusters 6 -nprobe 2` |
| IVFPQ | `-kclusters 6 -nprobe 2 -M 16 -nbits 8` |

1. **One parameter at a time** (validation, exact, `D = 10000`, base `C=50,
   ρ=0.8, τ=3, Tmax=2000`): `C ∈ {20, 50, 100}`, `ρ ∈ {0.7, 0.75, 0.8, 0.85}`,
   `τ ∈ {1, 2, 3, 5}`, `Tmax ∈ {500, 1000, 2000, 5000}` with adaptive 1 and 0.
2. **Combined runs** (validation, exact, `C = 50`, `D = 1000` and
   `D = 10000`): `ρ ∈ {0.7, 0.75, 0.8}` × `τ ∈ {3, 5}` × `Tmax ∈ {2000, 5000}`,
   adaptive 0. `ρ`, `τ` and `Tmax` are tuned on exact search only, since a
   pair `(Q, I)` is verified the same way whatever method retrieved it (§4.5).
3. **Selection.** The highest accurate rate at 5 px averaged over both `D`,
   then the lowest mean corner error: **`ρ = 0.8`, `τ = 5`, `Tmax = 5000`,
   adaptive 0**. It is also the best on each `D` alone, and costs about 27%
   more `T_verify` than `ρ = 0.75, τ = 5, Tmax = 2000` for +0.022 accurate
   rate. Adaptive stopping saved time but ended on less accurate homographies.
4. **Grid** (`validation-grid` and `test`): the selected configuration for
   every method, `D ∈ {1000, 5000, 10000, 25000}` and `C ∈ {20, 50, 100}`.
   For `D = 25000` the database holds the 24985 MIRFlickr images with at least
   one SIFT descriptor.

## 6. Pseudocode

The preprocessing (vocabulary, BoVW vectors, index) is that of `search`
([README.md §6](README.md#6-pseudocode)).

```text
verify(args):
    validate args                                    # before any image is read
    vocabulary, database BoVW, query BoVW <- as in search
    index <- Exact | LSH | Hypercube | IVFFlat | IVFPQ on the database BoVW
    query_features <- SIFT of every query                     # parallel, untimed
    for each query Q:
        TopC, T_candidates <- index.candidates(BoVW(Q), C)    # maybe fewer than C
        load SIFT of new images in TopC                       # parallel, untimed
        start timer
        for I in TopC:
            matches <- match_sift(Q, I, rho)
            result[I] <- estimate_ransac(matches, tau, Tmax, p, adaptive, seed)
        ranking <- sort TopC by (inliers desc, median asc, original rank asc)
        T_verify <- stop timer
        Recall/AP of first 10 of TopC and of ranking
        for j in 2..6: corner error of (I1, Ij) if Ij in TopC with a valid H
    write per-query blocks and summaries (all, illumination, viewpoint)

match_sift(Q, I, rho):
    if |I| < 2: return []
    for each query descriptor q:
        D1, D2, nearest <- two smallest squared distances to I (int32)
        if D2 > 0 and D1 < rho^2 * D2: keep (point of q, point of nearest)

estimate_ransac(matches, tau, Tmax, p, adaptive, seed):
    if |matches| < 4: return FAILURE
    rng <- mt19937_64(seed); limit <- Tmax; best <- NONE
    for t = 1 .. Tmax:
        if t > limit: break
        sample <- 4 distinct random matches
        if degenerate(sample): continue              # repeated points, collinear triple
        H <- normalized_DLT(sample); if invalid(H): continue
        inliers <- {i : error(H, matches[i]) < tau}
        if more inliers than best, or as many and smaller median:
            best <- (H, inliers)
            if adaptive: limit <- min(limit, ceil(log1p(-p) / log1p(-w^4))), w = |inliers| / |matches|
    if best = NONE or |best.inliers| < 4: return FAILURE
    H <- normalized_DLT(best.inliers); if invalid(H): return FAILURE
    final <- {i : error(H, matches[i]) < tau}        # all M matches again
    if |final| < 4 or final points degenerate in either image: return FAILURE
    return H, final, median error of final

normalized_DLT(correspondences):
    T, T' <- centroid to origin, mean distance sqrt(2), per image
    A <- two rows per normalized correspondence
    h <- last column of V in SVD(A) (full V); Hn <- h reshaped row by row
    H <- inverse(T') * Hn * T
    valid if every element finite and sigma3(H) / sigma1(H) > 1e-12
```
