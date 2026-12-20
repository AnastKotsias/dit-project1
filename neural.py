import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lightglue import LightGlue
from PIL import Image
from torchvision.transforms import v2, InterpolationMode


LOCAL_ROW_SIZE = 132
# Untimed LightGlue calls before the timed matching.
WARMUP_CALLS = 3

# Read the catalog of images from the cache directory.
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
                "path": manifest.parent / image_path,
                "width": int(width),
                "height": int(height),
                "start": int(start),
                "count": int(count),
            })
    return images

# Choose the torch device based on the requested option.
def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)

# Run the DINO feature extraction command.
def dino_command(args):
    # Read the catalog of images and resize them
    manifest = Path(args.cache) / "images.tsv"
    images = read_catalog(args.cache)
    device = choose_device(args.device)
    transform = v2.Compose([
        v2.Resize((256, 256), interpolation=InterpolationMode.BICUBIC,
                  antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    # Helper function to load and transform an image from disk.
    def load_image(path):
        with Image.open(path) as image:
            return transform(image.convert("RGB"))

    model = torch.hub.load("facebookresearch/dino:main", "dino_vits16")
    model = model.eval().to(device)
    output_path = manifest.parent / "dino.f32"
    with output_path.open("wb") as stream:
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size]
            tensor = torch.stack([load_image(image["path"]) for image in batch])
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
            embeddings.cpu().numpy().astype("<f4", copy=False).tofile(stream)

    print("wrote {} DINO embeddings to {}".format(len(images), output_path))

# Load the features for a single image from the mapped local.f32 rows.
def load_features(image, rows):
    points = torch.tensor(
        rows[image["start"]:image["start"] + image["count"]], dtype=torch.float32
    )
    return {
        "keypoints": points[None, :, :2],
        "scales": points[None, :, 2],
        "oris": points[None, :, 3],
        "descriptors": points[None, :, 4:],
        "image_size": torch.tensor(
            [[image["width"], image["height"]]], dtype=torch.float32
        ),
    }

# Match the features of a query image to a target image using LightGlue.
def match_pair(query, target, matcher, device, rows):
    query_features = load_features(query, rows)
    target_features = load_features(target, rows)
    if query_features["keypoints"].shape[1] == 0 or \
            target_features["keypoints"].shape[1] == 0:
        return [], 0.0

    query_features = {key: value.to(device) for key, value in query_features.items()}
    target_features = {key: value.to(device) for key, value in target_features.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        matches = matcher({
            "image0": query_features,
            "image1": target_features,
        })["matches"][0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = 1000.0 * (perf_counter() - start)
    return matches.cpu().tolist(), elapsed_ms

# Run the LightGlue matching command.
def lightglue_command(args):
    images = read_catalog(args.cache)
    catalog = {image["id"]: image for image in images}
    # Map local.f32 once, the rows of each image are sliced on demand.
    rows = np.memmap(
        Path(args.cache) / "local.f32", dtype="<f4", mode="r"
    ).reshape(-1, LOCAL_ROW_SIZE)
    device = choose_device(args.device)
    matcher = LightGlue(features="sift").eval().to(device)

    # Read and check every pair before any matching.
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

    # Untimed trial calls on a pair with points, so no pair time includes the setup.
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
            output.write("{}\t{}\t{}\t{:.6f}".format(
                query_id, target_id, len(matches), elapsed_ms
            ))
            for query_index, target_index in matches:
                output.write("\t{}\t{}".format(query_index, target_index))
            output.write("\n")

    print("wrote LightGlue matches to {}".format(args.out))

# Main entry point for the command-line.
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
    if getattr(args, "batch_size", 1) <= 0:
        parser.error("--batch-size must be strictly positive")

    if args.command == "dino":
        dino_command(args)
    else:
        lightglue_command(args)

# Run the main function only if this script is executed directly, not imported as a module.
# An uncaught error prints its traceback and exits with status 1.
if __name__ == "__main__":
    main()
