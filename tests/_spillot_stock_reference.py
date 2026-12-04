import argparse
from pathlib import Path
import sys

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/SpillOT"))
import SpillOT as stock
import SpillOTMemory as memory


def reference(raw, matrix, patch, seed, ignore_overexposed):
    channels, height, width = raw.shape
    q = patch + 4
    memory.configure_graph(stock, patch)
    image = raw.astype(np.float32)
    offsets = np.maximum(0, -image.min(axis=(1, 2)))
    image += offsets[:, None, None]
    result = raw.copy()
    ys, xs = np.indices((height - patch + 1, width - patch + 1))
    masks = memory.reflection_masks(ys.ravel(), xs.ravel(), height, width, q)
    for channel in range(channels):
        donors = np.flatnonzero(np.isclose(np.abs(matrix[channel]), 1))
        donors = donors[donors != channel]
        if not len(donors):
            continue
        target = image[channel:channel+1].copy()
        sources = image.copy()
        saturation = None
        if ignore_overexposed:
            saturation = stock._zero_overexposed_for_run(target, sources, raw,
                                                         [channel, *donors])
        full = stock.unfold_p16(stock.RP_pad2(target[None])).reshape(1, q, q, -1)
        stock.base2d, stock.rf = full, masks
        base = full[0, 2:-2, 2:-2].copy().reshape(patch*patch, -1)
        domino = np.empty_like(base)
        for i in range(base.shape[1]):
            np.random.seed(memory.patch_seed(seed, channel, i))
            _, permutation = stock._solve_one_plane(i)
            domino[:, i] = permutation[1:-1, 1:-1].ravel()
        delta, minimum, weights, support = memory.target_statistics(stock, base, domino)
        stock._init_compare_pool(
            sources[None, donors], base, delta, patch, minimum, weights, support,
            True, 0.05, 4, 1.25, True, 0.20, 0.60, True, 0.10)
        kept = base.copy()
        for i in range(len(donors)):
            kept[:, stock._process_compare_channel(i)] *= 0
        plane = stock._fold4d(kept[None], (height, width), (patch, patch))[0, 0]
        if saturation is not None and saturation.any():
            plane = stock._inpaint_with_k_median(plane, saturation)
        result[channel] = memory.restore_dtype(plane, raw.dtype, offsets[channel],
                                               raw[channel].min(), raw[channel].max())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--patch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--ignore-overexposed", action="store_true")
    args = parser.parse_args()
    image = tifffile.imread(args.image)
    selection = memory.load_selection(args.csv, image.shape[0], True)
    output = reference(image, selection, args.patch_size, args.seed, args.ignore_overexposed)
    tifffile.imwrite(args.image.with_name(args.image.stem + "_SpillOT.tif"), output, imagej=True)
