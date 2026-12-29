# Image Search with DINO v1 and LightGlue

Third programming assignment of *Software Development for Algorithmic
Problems* (K23γ, winter semester 2026–27). It extends the first two
assignments ([README.md](README.md), [README2.md](README2.md)).

For a query image `Q`, up to `C` database images are retrieved. The local
features of `Q` are matched with those of each candidate, and the candidates
are reranked by geometric verification. Two representations for retrieval and
two matchers give four systems:

| Retrieval representation | Classic matcher (ratio test) | LightGlue (SIFT weights) |
|---|---|---|
| BoVW histogram of RootSIFT | A | B |
| DINO v1 vector (ViT-S/16) | C | D |

The work is split into two steps of the `verify` program:

- `verify prepare` (C++) extracts SIFT points once, stores them with RootSIFT
  descriptors, trains the vocabulary, writes the BoVW vectors and then runs
  `neural.py dino` for the DINO vectors. Everything goes to one cache
  directory.
- `verify run` (C++) reads the cache and builds one of the five indexes of the
  first assignment. It retrieves the candidates, or takes the 115 fixed pairs,
  and matches every pair with the classic matcher. It then runs
  `neural.py lightglue` once for the whole pair list, estimates the
  homographies with the RANSAC of the second assignment and writes the results
  of both matchers.

Both matchers use the same points and the same RootSIFT descriptors, in pixel
coordinates of the original image. `search` is unchanged. The `verify` command
line of the second assignment is replaced by `prepare` and `run`; the version
described in [README2.md](README2.md) is on branch `main`.

## Contents

1. [Requirements and setup](#1-requirements-and-setup)
2. [Usage](#2-usage)
3. [Source files](#3-source-files)
4. [Method and design decisions](#4-method-and-design-decisions)
5. [Experimental study](#5-experimental-study)
6. [Pseudocode](#6-pseudocode)

## 1. Requirements and setup

### C++

The requirements of the second assignment
([README2.md §1](README2.md#1-requirements-and-build)):

- Linux, a C++20 compiler, CMake ≥ 3.20, `make`
- OpenCV ≥ 4.4 (`core`, `imgcodecs`, `features2d`); OpenMP is optional
- Eigen ≥ 3.3, header-only (`sudo apt install libeigen3-dev`)

```bash
make         # Release build in build/, creates the ./search and ./verify links
make test    # builds and runs the unit tests (no image data or Python needed)
make clean
```

Developed with GCC 11.4, CMake 3.22, OpenCV 4.5.4 and Eigen 3.4.0 on
Ubuntu 22.04.

### Python

`neural.py` runs the two pretrained models. LightGlue is not on PyPI and is
installed from its repository, at the commit we used:

```bash
python3 -m venv ~/.venvs/dit3
source ~/.venvs/dit3/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy pillow
pip install "lightglue @ git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73"
```

For a GPU, install the CUDA build of `torch` and `torchvision` instead of the
CPU one. Tested with:

| Package | Version |
|---|---|
| Python | 3.10.12 |
| `torch`, `torchvision` | 2.14.1+cpu, 0.29.2+cpu |
| `numpy`, `pillow` | 2.2.6, 12.3.0 |
| `lightglue` | commit `5a650c4` (installs `kornia` 0.8.2 as a dependency) |

`verify` starts `python3` from `PATH` and `neural.py` from the current
directory, so **the environment must be active and `verify` must be started
from the repository root**. `verify run` checks for `neural.py` before any
search or matching.

### Pretrained models

Neither model is retrained. Both are downloaded on first use and kept in
`~/.cache/torch/hub/`:

| Model | Loaded as | Weights file |
|---|---|---|
| DINO v1 ViT-S/16 (Meta) | `torch.hub.load("facebookresearch/dino:main", "dino_vits16")` | `dino_deitsmall16_pretrain.pth` |
| LightGlue for SIFT (CVG) | `LightGlue(features="sift")` | `sift_lightglue_v0-1_arxiv.pth` |

```text
$ sha256sum ~/.cache/torch/hub/checkpoints/*.pth
1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7  dino_deitsmall16_pretrain.pth
5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0  sift_lightglue_v0-1_arxiv.pth
```

- DINO weights: `https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth`.
  `dino:main` follows the main branch of the hub repository, which cannot be
  pinned there; the checksum identifies the weights we used.
- LightGlue weights: release `v0.1_arxiv` of `cvg/LightGlue`, fetched by the
  pinned package.
- LightGlue runs with its default configuration: match threshold
  `filter_threshold = 0.1`, early stopping `depth_confidence = 0.95`, point
  pruning `width_confidence = 0.99`, no mixed precision. `features="sift"`
  selects 128-value descriptors and adds the scale and orientation of each
  point to its position encoding.

### Data

The data of the first assignment ([README.md](README.md)): the full-size
HPatches sequences in `data/hpatches-sequences-release` and MIRFlickr-25K in
`data/mirflickr`, with the given `split.txt` (70 training, 23 validation and
23 test sequences).

### Hardware

All runs were made on CPU: AMD Ryzen 5 5500U (6 cores, 12 threads), 14 GB of
RAM, no GPU.

## 2. Usage

Both steps run from the repository root, with the Python environment of §1
active. The options are checked before any image is read, and those that
depend on the cache (`-m`, `-kclusters`, `-nbits`) right after the vectors are
read.

### Preparing the cache

`verify prepare` runs once for the data and the extraction settings:

```bash
./verify prepare -hp data/hpatches-sequences-release -mir data/mirflickr \
                 -split split.txt -cache cache -S 500 -vocab 256 -seed 1 \
                 -device auto -batch-size 32
```

| Option | Meaning | Default |
|---|---|---|
| `-hp`, `-mir` | HPatches and MIRFlickr-25K directories (must exist) | required |
| `-split`, `-cache` | split file and output directory, created if missing | required |
| `-S` | maximum SIFT points kept per image, the strongest responses | `500` |
| `-vocab` | visual words `V` of the RootSIFT vocabulary | `256` |
| `-seed` | seed of the vocabulary k-means | `1` |
| `-device` | DINO device: `auto` (CUDA if available), `cpu` or `cuda` | `auto` |
| `-batch-size` | images per DINO batch | `32` |

SIFT extraction and BoVW encoding run in parallel on `OMP_NUM_THREADS`
threads, or at most 4 if it is not set. The C++ part then runs:

```bash
python3 neural.py dino --cache cache --device auto --batch-size 32
```

`prepare` fails if the Python process does not exit with status 0. The cache
holds every training, validation and test image and every MIRFlickr image with
at least one SIFT point (24985 of the 25000):

| File | Written by | Contents, one row per … |
|---|---|---|
| `images.tsv` | C++ | image: `image_id path W H start m` |
| `local.f32` | C++ | point: `x y scale angle` and 128 RootSIFT values |
| `vocab.f32` | C++ | visual word: 128 values |
| `bovw.f32` | C++ | image: `V` values, ℓ2-normalized |
| `dino.f32` | Python | image: 384 values, the ℓ2-normalized CLS vector |
| `prepare.tsv` | C++ | setting or time: `key value` |

- Images are stored as training, validation, test, then MIRFlickr in ascending
  number. HPatches ids are `<sequence>/<n>` (e.g. `v_bird/1`), MIRFlickr ids
  the file name (e.g. `im123.jpg`).
- `path` is absolute, so the cache can be read from any directory. `start` is
  the first `local.f32` row of the image (from 0) and `m` its number of
  points; `W`, `H` are the size of the original image.
- The `.f32` files hold little-endian `float32` values row by row, without a
  header. The `angle` is in radians.
- `prepare.tsv` records the options, the thread count, the numbers of images,
  distractors and points, and the stage times (§4). It is written last, so it
  marks a finished `prepare`.

### Running an experiment

`verify run` reads the cache and writes one output directory per experiment.

```bash
# retrieval: BoVW (A, B) or DINO (C, D), both matchers on the same candidates
./verify run -cache cache -split split.txt -set validation -mode retrieval \
             -repr dino -D 10000 -ivfflat -kclusters 16 -nprobe 5 -C 50 \
             -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto \
             -out runs/dino-val

# fixed: the 115 pairs (I1, Ij), j = 2..6, of the set
./verify run -cache cache -split split.txt -set validation -mode fixed \
             -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 -seed 1 -device auto \
             -out runs/fixed-val
```

After the search and the classic matching, `run` starts one Python process
for the whole pair list:

```bash
python3 neural.py lightglue --cache cache --device auto \
        --pairs runs/dino-val/pairs.tsv --out runs/dino-val/lg.tsv
```

**Common options**

| Option | Meaning | Allowed values | Default |
|---|---|---|---|
| `-cache`, `-split` | cache directory of `prepare` and split file | | required |
| `-set` | evaluation set | `validation`, `test` | required |
| `-out` | output directory, created if missing | | required |
| `-mode` | retrieval, or the 115 known pairs | `retrieval`, `fixed` | `retrieval` |
| `-rho` | ratio test of the classic matcher: `d1 < ρ·d2` | `0 < ρ < 1` | `0.8` |
| `-tau` | reprojection threshold in pixels | `> 0` | `3` |
| `-T`, `-p` | maximum RANSAC trials and confidence | `T > 0`, `0 < p < 1` | `2000`, `0.99` |
| `-adaptive` | adaptive trial limit (1) or all `T` trials (0) | `0`, `1` | `1` |
| `-seed` | seed of the index and of RANSAC | integer | `1` |
| `-device` | LightGlue device | `auto`, `cpu`, `cuda` | `auto` |

**Retrieval options.** `-repr bovw|dino` (required) selects the vectors of the
search, `-D` (required, one of `1000`, `5000`, `10000`, `25000`) the number of
distractors, and `-C` (default `50`, at least 10) the candidates returned per
query. Exactly one method is given, with **all** of its options:

| Method | Options |
|---|---|
| `-exact` | none |
| `-lsh` | `-k` hash functions per table, `-L` tables, `-w` bucket width |
| `-hypercube` | `-k` bits per vertex (at most 20), `-w` bucket width, `-probes` vertices with the initial one, `-M` vectors examined per query |
| `-ivfflat` | `-kclusters` clusters, `-nprobe` clusters searched |
| `-ivfpq` | `-kclusters`, `-nprobe` as in IVFFlat, `-m` subvectors, `-nbits` bits per subvector code |

- `1 ≤ nprobe ≤ kclusters`. For IVFPQ, `-m` must divide the vector size
  (`V` for BoVW, 384 for DINO).
- The IVF clusters and the PQ codebooks are trained on the 420 training
  images (§4), so `-kclusters` and `2^nbits` can be at most 420.
- Options of another method, or any method or retrieval option with
  `-mode fixed`, are rejected.
- For `D = 25000` the database holds the 24985 MIRFlickr images with SIFT
  points; `run.tsv` records this number.

### Output

Every TSV is UTF-8, TAB-separated, without a header, with `.` for decimals and
`NA` for an undefined value. Ranks start from 1 and point indices from 0
within each image.

| File | Mode | One line per … |
|---|---|---|
| `pairs.tsv` | both | pair: `query_id target_id rank` |
| `classic.tsv`, `lg.tsv` | both | pair: `query_id target_id K ms i0 j0 … iK−1 jK−1` |
| `results-classic.tsv`, `results-lg.tsv` | retrieval | candidate, in final order per query |
| `results-classic.tsv`, `results-lg.tsv` | fixed | pair, in `pairs.tsv` order |
| `inliers-classic.tsv`, `inliers-lg.tsv` | both | pair, in the order of the results file |
| `queries.tsv` | retrieval | query and matcher (`classic`, then `lg`) |
| `summary-fixed.tsv` | fixed | matcher: `split matcher mean_gt_fraction mean_est_fraction mean_corner_px success_rate` |
| `run.tsv` | both | setting or stage time: `key value` |

- **`pairs.tsv`.** In retrieval, `rank` is the initial position of the
  candidate; in fixed mode it is `j − 1` for the target `Ij`.
- **Matches.** `i` is a point of the query, `j` a point of the target, and `ms`
  the matcher time of the pair. A pair with `K = 0` has only the first four
  fields and stays in the results. Both files are read back, and the run fails
  unless each pair has exactly one record, in order, with known ids and every
  index below the point count of its image. It also fails if the Python
  process does not exit with status 0.
- **Retrieval results:**
  `query_id target_id rank_before rank_after matches valid_H inliers median_px`,
  where `median_px` is the median reprojection error of the final inliers.
- **Fixed results:** `query_id target_id matches gt_matches gt_match_fraction
  inliers est_match_fraction valid_H corner_px success match_ms ransac_ms`.
  A pair succeeds when `corner_px < 5`. A stage that did not run, such as
  RANSAC with fewer than 4 matches, has time 0.
- **Final inliers:** `query_id target_id L h11 … h33 k0 … kL−1`, the estimated
  `H` (query to target pixels) and the positions of the final inliers in the
  pair's record of `classic.tsv` or `lg.tsv`, from 0. A pair without a valid
  `H` has only `query_id target_id 0`. These files feed the figures of the
  report.
- **`queries.tsv`:** `query_id matcher candidates recall_C ann_overlap_C
  R5_before R10_before AP10_before R5_after R10_after AP10_after search_ms
  match_ms verify_ms total_ms`. Both matchers get the same `search_ms`.
- **`run.tsv`** holds the options of the run (only those of the selected
  method), the number of distractors used, and the stage times in seconds
  (§4). It is written last, so it marks a finished run.

Examples:

```text
pairs.tsv                i_autannes/1  i_autannes/6  1
lg.tsv                   i_autannes/1  i_autannes/6  186  164.077901  0  298  2  268  …
results-lg.tsv           i_autannes/1  i_autannes/4  5  3  69  1  39  0.667214
queries.tsv              i_autannes/1  lg  10  1.000000  1.000000  …  0.091753  1613.477577  5.001500  1618.570830
results-lg.tsv (fixed)   i_autannes/1  i_autannes/2  60  47  0.783333  48  0.800000  1  1.110525  1  95.993675  0.226406
summary-fixed.tsv        validation  lg  0.788048  0.806872  12.002581  0.704348
```

### Experiment scripts

- [scripts/verify_experiments.sh](scripts/verify_experiments.sh)
  `matching|tune|validation|test` runs the experimental study (§5), one
  directory per run in `runs/`, named after its settings. A run with a
  `run.tsv` is skipped, so an interrupted phase can be started again. Every
  setting is an environment variable (e.g. `RUNS_DIR`, `FROZEN_MATCHING`,
  `BOVW_METHODS`), and `DRY_RUN=1` prints the commands without running them.
- [scripts/collect_results.py](scripts/collect_results.py) `[runs]
  [results/project3]` reads every finished run and writes
  `summary-retrieval.csv` and `summary-fixed.csv`: one row per run, matcher and
  query group (all, illumination `i_`, viewpoint `v_`), with the means of
  `queries.tsv` or of the fixed results.
- [scripts/report_tables.py](scripts/report_tables.py) `[results/project3]
  [report/generated]` writes the LaTeX tables and pgfplots figures of the
  report from the two summaries and `prepare.tsv`.
- [scripts/report_cases.py](scripts/report_cases.py) `[run] [cache]
  [report/generated] [matcher]` draws one success and one failure of a
  retrieval run, with their matches and final inliers. It needs Pillow, so it
  runs with the Python of §1.

## 3. Source files

The full tree is in [README.md §3](README.md#3-source-files) and
[README2.md §3](README2.md#3-source-files). Files added or changed for this
assignment:

| File (header in `include/`, source in `src/`) | Contents |
|---|---|
| `src/verify_main.cpp` | `verify prepare` and `verify run` |
| `app/command_line` | `parse_prepare_args`, `parse_run_args` |
| `app/python_process` | `run_python`: starts `python3` with `posix_spawnp` and waits for it |
| `data/prepare` | the cache: SIFT, RootSIFT, vocabulary, BoVW, the DINO process, `prepare.tsv` |
| `data/prepared_cache` | reads `images.tsv`, the `.f32` rows and the points of one image; selects queries, database and training images |
| `data/pipeline` | `parallel_for_images`, the OpenMP loop of `prepare` |
| `app/run` | `verify run`: index, search, both matchers, RANSAC, results, stage times |
| `geometry/local_features` | at most `S` SIFT points per image, with scale and orientation |
| `geometry/descriptor_matching` | `match_rootsift`, the ratio test on float RootSIFT |
| `geometry/geometric_verification` | the RANSAC time of each pair |
| `evaluation/geometric_evaluation` | `gt_matches` under the known homography |
| `evaluation/run_output` | every output file of `run`, the matcher file reader, `ann_overlap_C` |
| `search/*` | IVFFlat and IVFPQ trained on given training vectors |
| [neural.py](neural.py) | `dino` and `lightglue` |
| [scripts/](scripts/) | the experiment driver and the summary tables (§2) |

## 4. Method and design decisions

### 4.1 Data flow

```text
verify prepare
  HPatches (train, val, test) + MIRFlickr ─► SIFT, at most S points ─► RootSIFT ─► local.f32
                                    training RootSIFT ─► k-means ─► vocab.f32
                       RootSIFT of every image + vocab ─► BoVW, ℓ2 ─► bovw.f32
                   python3 neural.py dino: every image ─► DINO CLS, ℓ2 ─► dino.f32

verify run -mode retrieval
  bovw.f32 | dino.f32 ─► index on 115 + D database vectors (IVF trained on the 420 training vectors)
  query I1 ─► TopC ────────────────────────────────────────────────────────── search_ms
          ─► pairs.tsv
          ─► classic matcher on the local.f32 rows ─► classic.tsv ─────────── match_ms
          ─► python3 neural.py lightglue, all pairs ─► lg.tsv ─────────────── match_ms
          ─► RANSAC per pair and matcher, rerank ──────────────────────────── verify_ms
          ─► results-classic.tsv, results-lg.tsv, queries.tsv, run.tsv
          ─► inliers-classic.tsv, inliers-lg.tsv

verify run -mode fixed
  (I1, Ij), j = 2..6 ─► pairs.tsv ─► both matchers ─► RANSAC
          ─► H_1_j ─► results-classic.tsv, results-lg.tsv, summary-fixed.tsv, run.tsv
          ─► inliers-classic.tsv, inliers-lg.tsv
```

### 4.2 Local features

- **Extraction.** `cv::SIFT::create(S)` on the grayscale original image keeps
  the `S` strongest responses. OpenCV may return a few more points tied at the
  last response, so the list is cut to `S`.
- **Point.** `x`, `y` in pixels of the original image, `scale` = the keypoint
  size, `angle` = its OpenCV angle converted from degrees to radians. These are
  the values the official LightGlue SIFT extractor passes to the model.
- **RootSIFT.** `r_k = √(d_k / Σ_l d_l)`, computed once in `prepare`. Every
  row has unit ℓ2 norm, the same descriptor as the `rootsift` option of the
  official extractor. A descriptor with `Σ d_l = 0` has no RootSIFT and is
  dropped with its point.
- **One set of features.** The same rows feed the vocabulary, the BoVW
  vectors, the classic matcher and LightGlue, so both matchers see exactly the
  same points.

### 4.3 BoVW and DINO vectors

- **Vocabulary.** k-means of the first assignment, with `V = -vocab` words, on
  all RootSIFT descriptors of the 420 training images and seeded by `-seed`.
- **BoVW.** Each descriptor votes for its nearest word; the histogram is divided
  by its ℓ2 norm. An image without points would keep a zero row, but no cached
  image has one.
- **DINO.** `dino_vits16` from `torch.hub`, in evaluation mode. Each original
  image is converted to RGB, resized directly to 256×256 with bicubic
  interpolation and no crop, and normalized with the ImageNet mean and
  standard deviation. The CLS vector (384 values) is divided by its ℓ2 norm.
  Images go through the model in batches of `-batch-size`.

### 4.4 Database, queries and training

- For a set (validation or test), the 23 queries are the `I1` of its
  sequences, and the database holds their 115 images `I2…I6` plus `D`
  distractors. Queries are never in the database.
- **Distractors.** The first `D` MIRFlickr images of `images.tsv`, i.e. in
  ascending number, among those with SIFT points. Every system and both sets
  use the same ids, and a smaller `D` is a prefix of a larger one. For
  `D = 25000` only 24985 images have points.
- **Index training.** The IVF clusters and the PQ codebooks are trained only on
  the 420 vectors of the training images, of the representation searched. The
  first assignment trained on a sample of the database; here no validation or
  test image takes part in training, and one index serves every `D` with the
  same codebooks. All database vectors are then assigned to their nearest
  cluster and encoded.
- Exact search, LSH and Hypercube are those of the first assignment; LSH and
  Hypercube are seeded by `-seed`.
- **Order of TopC.** Exact, LSH, Hypercube and IVFFlat order their candidates
  by exact distance, IVFPQ by its ADC distance, as in the first assignment.
  Equal distances go to the lower database position, so the exhaustive list
  is unique.
- **`ann_overlap_C`** `= |TopC ∩ TopC_exact| / |TopC_exact|`, from a second,
  exhaustive search on the same database after the timed search; 1 for
  `-exact`.

### 4.5 Matchers

- **Classic.** For each query point, the two smallest squared distances
  `D1 ≤ D2` to the target RootSIFT rows. The match is kept when
  `d1 < ρ·d2`, computed as `D1 < ρ²·D2` in `double`. `D2 = 0` and a target with
  fewer than two points give no match. There is no cross-check, as in the
  second assignment. Rows have unit norm, so `D ≤ 4` and `float` is accurate
  enough; the 128 differences are summed in 8 separate partial sums, which the
  compiler turns into SIMD code.
- **LightGlue.** `LightGlue(features="sift")` with its default thresholds
  (§1). For each pair, the rows of both images are taken from one memory map of
  `local.f32`: keypoints, scales, orientations, descriptors and the image size
  `(W, H)`, with which LightGlue normalizes the keypoints. The returned index
  pairs are written as they are.
- Both matchers return pairs `(i, j)` of point indices, from the query to the
  target, the same direction as `H_1_j`. `run` turns them into pixel
  coordinates for RANSAC.

### 4.6 Geometric verification and ranking

- RANSAC with normalized DLT, the refit on all inliers and the checks of the
  second assignment ([README2.md §4.3–4.5](README2.md#43-homography-and-normalized-dlt)),
  with `-tau`, `-T`, `-p`, `-adaptive` and `-seed`. After the refit all
  matches are scored again with the same `τ`, for both matchers.
- **Valid estimate.** At least four final inliers that are not degenerate in
  either image ([README2.md §4.4](README2.md#44-degeneracy-checks)), and a
  finite, numerically invertible `H` from query to target. With fewer than
  four matches RANSAC is skipped and the estimate is invalid.
- **Reranking (retrieval).** Valid estimates first, by more final inliers, then
  smaller `median_px`, then better initial rank. The other candidates follow in
  their initial order, with `valid_H = 0`, `inliers = 0`, `median_px = NA`.
- **Exact fits.** With four or five final inliers, the refit passes almost
  exactly through them, so `median_px` is about `1e-12` px. Spurious fits on
  distractors with that few inliers therefore tie-break on numerical noise.
  `median_px` is written with 6 significant digits, so such values stay
  visible instead of printing as 0.

### 4.7 Evaluation

- **Retrieval.** Recall@5, Recall@10 and AP@10 as in the first assignment,
  before (initial order) and after reranking, always divided by the 5 relevant
  images; an empty list gives 0. `recall_C` is the fraction of the 5 relevant
  images in the initial list.
- **Fixed pairs.** `gt_matches` counts the matches with
  `‖π(H_GT·p̃) − p′‖₂ < τ` in pixels of `Ij`; `inliers` uses the final estimate
  instead. `corner_px` is the mean distance of the four corners of `I1` under
  the two homographies (as in [README2.md §4.7](README2.md#47-evaluation)).
  A pair succeeds when `corner_px < 5`.
- **Summary.** The three means of `summary-fixed.tsv` skip the `NA` entries of
  their field; `success_rate` divides by all 115 pairs.
- `H_1_j` is read from the directory of `Ij`, through its path in
  `images.tsv`, and only in the evaluation of fixed mode.

### 4.8 Timing

All times use `std::chrono::steady_clock` in C++ and `time.perf_counter` in
Python, with the features already in memory.

- **Per query** (`queries.tsv`, ms): `search_ms` is one `candidates` call;
  `match_ms` sums the matcher times of all its candidates; `verify_ms` is the
  RANSAC of all candidates and the final sort; `total_ms` is their sum. The
  search time is charged to both systems of a representation.
- **Classic matcher:** only `match_rootsift`; the rows are read before.
- **LightGlue:** only the model call, after the features are on the device.
  On CUDA the device is synchronized before and after. Three untimed calls on
  the first pair with points come before the timed matching, so no pair pays
  for the setup.
- **Stages of a run** (`run.tsv`, s): `read_s` (catalog, vectors, `local.f32`
  rows, matcher files), `index_build_s`, `search_s`, `exact_search_s` (for
  `ann_overlap_C`, not in `search_ms`), `classic_match_s`, `lightglue_s` (the
  whole Python process: start, model load, warm-up, matching, `lg.tsv`),
  `verify_s`, `evaluation_s` (fixed only), `write_s` and the total wall time
  `total_s`.
- **Stages of prepare** (`prepare.tsv`, s): `extraction_s` (read, SIFT,
  RootSIFT), `vocabulary_s`, `encoding_s` (BoVW), `write_s`, `dino_s` (the
  whole Python process) and `total_s`.
- **A new query** (`prepare.tsv`, ms per image): `query_features_ms` reads the
  46 validation and test queries again, one at a time, and extracts SIFT and
  RootSIFT; `query_bovw_ms` encodes their BoVW vectors; `query_dino_ms` is
  `dino_s` divided by the number of images, from the batched run. Every system
  needs the local features of the query for matching; A and B also need its
  BoVW vector, C and D its DINO vector.
- Search, matching and RANSAC run on one thread. Only the extraction and
  encoding of `prepare` run in parallel.

### 4.9 Reproducibility and tests

- Every random step derives from `-seed`: the vocabulary k-means in `prepare`,
  and the index and RANSAC (re-seeded for every pair) in `run`. DINO and
  LightGlue inference have no random step, so `-seed` does not affect them.
- A rerun with the same options gives the same files apart from the times.
- `make test` runs the unit tests ([tests/unit_tests.cpp](tests/unit_tests.cpp)).
  For this assignment they cover the `run` options, the cache reader and the
  image selection, the `local.f32` reader, the RootSIFT
  matcher, IVF training on training vectors, `ann_overlap_C`, `gt_matches`,
  and the format and `NA` rules of every output file, including the reader of
  `lg.tsv`.

## 5. Experimental study

All runs use the cache of `prepare` with `-S 500 -vocab 256 -seed 1
-batch-size 32`, `p = 0.99`, `-seed 1` and `-device auto` (CPU). They are made
by [scripts/verify_experiments.sh](scripts/verify_experiments.sh) and summarized
by [scripts/collect_results.py](scripts/collect_results.py) in
`results/project3/`:

1. **Matching** (`matching`, fixed validation pairs). From the base `ρ = 0.8,
   τ = 3, T = 2000, adaptive 1`, one value changed at a time:
   `ρ ∈ {0.7, 0.75, 0.85, 0.9}`, `τ ∈ {1, 2, 5, 8}`, `T ∈ {500, 1000, 5000}`, and
   `T ∈ {500, 1000, 2000, 5000}` with adaptive 0. The two changes that helped,
   `τ = 5` and adaptive 0, were then run together for every `T`. The setting
   with the highest success rate is kept for every later run.
2. **Indexes** (`tune`, validation, `D = 10000`, `C = 50`, for BoVW and DINO).
   From a base setting of each method, one option changed at a time. For each
   representation and method, the selected setting has the highest
   `recall_C` among those with a lower mean search time than the exact search
   of the same representation; ties go to the higher `ann_overlap_C`, then
   to the lower search time.
3. **Grid** (`validation` and `test`). The selected settings for every
   representation and method, `D ∈ {1000, 5000, 10000, 25000}` with `C = 50`,
   and `C ∈ {20, 100}` with `D = 10000`, plus the fixed pairs of the set once.

### 5.1 Selected settings

**Matching and RANSAC:** `ρ = 0.8, τ = 5, T = 5000, p = 0.99, adaptive 0`.
Success rate on the 115 fixed validation pairs (RANSAC time per pair in ms):

| ρ, τ, T, adaptive | Classic | LightGlue | RANSAC ms (classic / LG) |
|---|---|---|---|
| 0.8, 3, 2000, 1 (base) | .626 | .704 | 1.5 / 0.9 |
| 0.8, 5, 2000, 1 | .678 | .739 | 1.4 / 0.7 |
| 0.8, 3, 5000, 0 | .696 | .783 | 85.9 / 97.3 |
| 0.8, 5, 1000, 0 | .739 | .791 | 15.6 / 17.9 |
| 0.8, 5, 2000, 0 | .730 | .809 | 31.0 / 35.7 |
| **0.8, 5, 5000, 0** | .730 | **.835** | 78.5 / 89.2 |

`ρ` changes only the classic matcher and moves its rate by at most 3 pairs.
With adaptive 1 the trial limit stops RANSAC early, so every `T ≥ 1000` gives
the same result. The selected setting has the highest LightGlue rate; the
classic rate is one pair below its best (`T = 1000`).

**Indexes** (`recall_C`, mean search ms at `D = 10000`, validation; exact
search: BoVW 1.25 ms, DINO 1.88 ms):

| Method | BoVW | DINO |
|---|---|---|
| LSH | `-k 6 -L 8 -w 2` (.600, 0.68) | `-k 4 -L 8 -w 2` (.948, 1.41) |
| Hypercube | `-k 8 -w 2 -probes 20 -M 2000` (.557, 0.49) | `-k 10 -w 2 -probes 50 -M 2000` (.809, 0.74) |
| IVFFlat | `-kclusters 16 -nprobe 4` (.774, 0.94) | `-kclusters 16 -nprobe 4` (.974, 1.44) |
| IVFPQ | `-kclusters 16 -nprobe 4 -m 32 -nbits 8` (.739, 0.25) | `-kclusters 8 -nprobe 4 -m 16 -nbits 8` (1.000, 0.25) |

They are the defaults `FROZEN_MATCHING`, `BOVW_METHODS` and `DINO_METHODS` of
[scripts/verify_experiments.sh](scripts/verify_experiments.sh).

### 5.2 Results

- [results/project3/summary-retrieval.csv](results/project3/summary-retrieval.csv):
  every retrieval run (tune, validation, test), one row per matcher and query
  group, with its settings, the means of `queries.tsv`, `below_C` and the
  stage times of `run.tsv`.
- [results/project3/summary-fixed.csv](results/project3/summary-fixed.csv):
  every fixed run, the four values of `summary-fixed.tsv` per matcher and
  group, plus the valid-H rate and the mean times per pair.
- [results/project3/prepare.tsv](results/project3/prepare.tsv): the
  `prepare.tsv` of the cache used by all runs.
- The analysis is in the report, [report/Report-3.pdf](report/Report-3.pdf).

The four systems on test (exact search, `D = 10000`, `C = 50`, means per
query):

| System | Recall@C | mAP@10 before | mAP@10 after | total ms |
|---|---|---|---|---|
| A (BoVW, classic) | .765 | .583 | .748 | 2250 |
| B (BoVW, LightGlue) | .765 | .583 | .765 | 9855 |
| C (DINO, classic) | .991 | .957 | .920 | 2226 |
| D (DINO, LightGlue) | .991 | .957 | .967 | 10293 |

Fixed test pairs (`summary-fixed.tsv`): classic `0.756 0.828 8.04 0.791`,
LightGlue `0.893 0.930 66.07 0.844` (gt fraction, est fraction, corner px,
success rate). The mean corner error of LightGlue comes from a few valid but
wrong homographies of thousands of pixels; the success rate counts them as
failures.

### 5.3 Cost and memory

`prepare` of the whole cache (25681 images, 24985 distractors, 10,540,485
points, 4 threads): extraction 363 s, vocabulary 60 s, BoVW 21 s, write 7 s,
DINO 2288 s, total 2746 s (45:46). A new query costs 138 ms for its SIFT and
RootSIFT, plus 3 ms for BoVW or 89 ms for DINO.

Peak resident memory: 5.2 GB for `prepare` (`/usr/bin/time -v`), and 1.1 GB
for the largest run (test, DINO, exact, `D = 25000`, `C = 50`, 275 s), of
which 0.3 GB for `verify` and 0.8 GB for the LightGlue process that runs
alongside it.

### 5.4 Reproduction

With the cache of §2 and the Python environment of §1 active:

```bash
scripts/verify_experiments.sh matching
# τ = 5 with adaptive 0, for every T
BASE_MATCHING="0.8 5 2000 1" RHO_VALUES= TAU_VALUES= T_VALUES= \
    scripts/verify_experiments.sh matching
scripts/verify_experiments.sh tune
scripts/verify_experiments.sh validation
scripts/verify_experiments.sh test
python3 scripts/collect_results.py runs results/project3
cp cache/prepare.tsv results/project3/
python3 scripts/report_tables.py
~/.venvs/dit3/bin/python scripts/report_cases.py
```

On the CPU of §1 a retrieval run takes about 5 min with `C = 50` and 9 min
with `C = 100`, mostly LightGlue and RANSAC: matching 9 min, tune 5 h,
validation 4 h, test 5 h.

## 6. Pseudocode

```text
verify prepare(args):
    validate args; check that neural.py exists
    catalog <- HPatches training, validation, test images, then MIRFlickr in ascending number
    for each training image (parallel):  points, RootSIFT <- extract(image, S)
    write their images.tsv lines and local.f32 rows
    vocab <- kmeans(RootSIFT of the training images, V, seed); write vocab.f32
    write the BoVW rows of the training images
    for each other image, in batches (parallel):
        points, RootSIFT <- extract(image, S)
        skip a MIRFlickr image without points
        write its images.tsv line, local.f32 rows, BoVW row
    time the extraction of the 46 validation and test queries, one at a time
    run_python(neural.py dino)                       # fails unless status 0
    write prepare.tsv

extract(image, S):
    keypoints, d <- SIFT(grayscale image), the S strongest responses
    drop descriptors with sum 0, with their points
    r_k <- sqrt(d_k / sum_l d_l)
    rows <- (x, y, size, radians(angle), r)

encode_bovw(RootSIFT, vocab):
    h[w] <- fraction of descriptors whose nearest word is w
    return h / ||h||_2

verify run(args):
    validate args; check that neural.py exists
    catalog <- images.tsv
    queries <- I1 of the set; database <- I2..I6 of the set, first D distractors
    if retrieval:
        vectors <- bovw.f32 | dino.f32
        index <- method on the database vectors, IVF trained on the 420 training vectors
        for each query: TopC, search_ms <- index.candidates(vector, C)
        exact TopC of the same database -> ann_overlap_C        # untimed
        pairs <- (query, candidate, initial rank) for each query, in TopC order
    else:
        pairs <- (I1, Ij, j - 1), j = 2..6, for each query
    write pairs.tsv
    for each pair: classic[pair] <- match_rootsift(rows of query, rows of target, rho), timed
    write classic.tsv
    run_python(neural.py lightglue --pairs pairs.tsv --out lg.tsv)
    read classic.tsv and lg.tsv back: one record per pair, in order, indices in range
    for matcher in (classic, lg):
        for each query:
            for each of its pairs:
                if matches >= 4: H, inliers, median <- ransac(matches, tau, T, p, adaptive, seed), timed
            if retrieval: sort by (valid desc, inliers desc, median asc, initial rank asc), timed
    write inliers-classic.tsv, inliers-lg.tsv: H and final inlier positions of every pair
    if retrieval: write results-classic.tsv, results-lg.tsv, queries.tsv
    else: compare with H_1_j; write results-classic.tsv, results-lg.tsv, summary-fixed.tsv
    write run.tsv

match_rootsift(Q, I, rho):
    if |I| < 2: return []
    for each query row q:
        D1, D2, nearest <- two smallest squared distances to the rows of I
        if D2 > 0 and D1 < rho^2 * D2: keep (index of q, nearest)

neural.py dino:
    model <- torch.hub dino_vits16, eval mode
    for each batch of images.tsv: RGB, resize 256x256 bicubic, ImageNet normalization
        write the l2-normalized CLS vectors to dino.f32

neural.py lightglue:
    rows <- memory map of local.f32; matcher <- LightGlue(features="sift")
    read and check every pair of pairs.tsv
    3 untimed calls on the first pair with points
    for each pair: matches, ms <- matcher(features of both images), timed
        write "query target K ms i0 j0 ..." to lg.tsv
```
