import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lightglue import LightGlue
from PIL import Image
from torchvision.transforms import v2, InterpolationMode


# x, y, scale, angle and 128 RootSIFT values per local.f32 row
LOCAL_ROW_SIZE = 132
# untimed LightGlue calls before the timed matching
WARMUP_CALLS = 3

# images.tsv lines in order: id, path, W, H, first local.f32 row, m
def read_catalog(cache):
    manifest = Path(cache) / "images.tsv"
    images = []
    with manifest.open(encoding="utf-8") as tsv:
        for line in tsv:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 6:
                raise RuntimeError("malformed images.tsv record")
            image_id, image_path, width, height, start, count = fields
            images.append({
                "id": image_id,
                # an absolute path replaces the cache directory
                "path": manifest.parent / image_path,
                "width": int(width),
                "height": int(height),
                "start": int(start),
                "count": int(count),
            })
    return images

# auto: cuda when available, else cpu; an explicit cuda needs CUDA
def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)

# dino.f32: one l2-normalized CLS vector of 384 values per catalog image
def dino_command(args):
    manifest = Path(args.cache) / "images.tsv"
    images = read_catalog(args.cache)
    device = choose_device(args.device)
    # direct 256x256 bicubic resize, no crop, ImageNet mean and std
    transform = v2.Compose([
        v2.Resize((256, 256), interpolation=InterpolationMode.BICUBIC,
                  antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # the original image as RGB, transformed
    def load_image(path):
        with Image.open(path) as image:
            return transform(image.convert("RGB"))

    # official ViT-S/16 weights, no retraining
    model = torch.hub.load("facebookresearch/dino:main", "dino_vits16")
    model = model.eval().to(device)
    output_path = manifest.parent / "dino.f32"
    with output_path.open("wb") as stream:
        # batches in catalog order, so row i is image i
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size]
            tensor = torch.stack([load_image(image["path"]) for image in batch])
            # the model returns the CLS token, then x / ||x||_2
            with torch.inference_mode():
                embeddings = torch.nn.functional.normalize(
                    model(tensor.to(device)), dim=-1
                )
            if embeddings.ndim != 2 or embeddings.shape[1] != 384:
                raise RuntimeError(
                    "DINO returned shape {}, expected batch x 384".format(
                        tuple(embeddings.shape)
                    )
                )
            # little-endian float32, no header
            embeddings.cpu().numpy().astype("<f4", copy=False).tofile(stream)

    print("wrote {} DINO embeddings to {}".format(len(images), output_path))

# the m rows of an image as the LightGlue input, batch of one
def load_features(image, rows):
    points = torch.tensor(
        rows[image["start"]:image["start"] + image["count"]], dtype=torch.float32
    )
    return {
        "keypoints": points[None, :, :2],
        "scales": points[None, :, 2],
        # angle in radians
        "oris": points[None, :, 3],
        "descriptors": points[None, :, 4:],
        # W, H of the original image, for the point normalization
        "image_size": torch.tensor(
            [[image["width"], image["height"]]], dtype=torch.float32
        ),
    }

# LightGlue matches of a pair and the matcher time in ms
def match_pair(query, target, matcher, device, rows):
    query_features = load_features(query, rows)
    target_features = load_features(target, rows)
    # no points on one side: K = 0, time 0
    if query_features["keypoints"].shape[1] == 0 or \
            target_features["keypoints"].shape[1] == 0:
        return [], 0.0

    query_features = {key: value.to(device) for key, value in query_features.items()}
    target_features = {key: value.to(device) for key, value in target_features.items()}
    # only the model call is timed, cuda synchronized around it
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        matches = matcher({
            "image0": query_features,
            "image1": target_features,
        # K x 2 pairs (i, j): query point i, target point j
        })["matches"][0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = 1000.0 * (perf_counter() - start)
    return matches.cpu().tolist(), elapsed_ms

# lg.tsv: one line per pairs.tsv line, the same order
def lightglue_command(args):
    images = read_catalog(args.cache)
    catalog = {image["id"]: image for image in images}
    # local.f32 mapped once, each image's rows sliced on demand
    rows = np.memmap(
        Path(args.cache) / "local.f32", dtype="<f4", mode="r"
    ).reshape(-1, LOCAL_ROW_SIZE)
    device = choose_device(args.device)
    # official SIFT weights, default thresholds
    matcher = LightGlue(features="sift").eval().to(device)

    # every pair read and checked before any matching
    pairs = []
    with Path(args.pairs).open(encoding="utf-8") as pairs_file:
        for line_number, line in enumerate(pairs_file, start=1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 3:
                raise RuntimeError(
                    "malformed pairs.tsv record at line {}".format(line_number)
                )
            query_id, target_id, _rank = fields
            if query_id not in catalog or target_id not in catalog:
                raise RuntimeError(
                    "unknown image ID in pairs.tsv line {}".format(line_number)
                )
            pairs.append((query_id, target_id))

    # untimed calls on the first pair with points, so no pair time has the setup
    for query_id, target_id in pairs:
        if catalog[query_id]["count"] > 0 and catalog[target_id]["count"] > 0:
            for _ in range(WARMUP_CALLS):
                match_pair(catalog[query_id], catalog[target_id], matcher, device, rows)
            break

    with Path(args.out).open("w", encoding="utf-8", newline="\n") as output:
        for query_id, target_id in pairs:
            matches, elapsed_ms = match_pair(
                catalog[query_id], catalog[target_id], matcher, device, rows
            )
            # query_id target_id K ms, then i0 j0 ... iK-1 jK-1
            output.write("{}\t{}\t{}\t{:.6f}".format(
                query_id, target_id, len(matches), elapsed_ms
            ))
            for query_index, target_index in matches:
                output.write("\t{}\t{}".format(query_index, target_index))
            output.write("\n")

    print("wrote LightGlue matches to {}".format(args.out))

# neural.py dino | lightglue, called by verify prepare and verify run
def main():
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)

    dino = subcommands.add_parser("dino")
    dino.add_argument("--cache", required=True)
    dino.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    dino.add_argument("--batch-size", type=int, default=32)

    lightglue = subcommands.add_parser("lightglue")
    lightglue.add_argument("--cache", required=True)
    lightglue.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    lightglue.add_argument("--pairs", required=True)
    lightglue.add_argument("--out", required=True)

    args = parser.parse_args()
    # only dino has a batch size
    if getattr(args, "batch_size", 1) <= 0:
        parser.error("--batch-size must be strictly positive")

    if args.command == "dino":
        dino_command(args)
    else:
        lightglue_command(args)

# an uncaught error prints its traceback and exits with status 1, which verify reports
if __name__ == "__main__":
    main()
