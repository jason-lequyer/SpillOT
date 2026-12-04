# Copyright 2025, Jason Lequyer, Ferris Nowlan and Laurence Pelletier.
# All rights reserved.
# Sinai Health System - Lunenfeld Tanenbaum Research Institute
# 600 University Avenue, Room 1070, Toronto, ON M5G 1X5, Canada
#

import os, sys, time
import numpy as np
from tifffile import imread, imwrite
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter
import concurrent.futures as cf
import multiprocessing as mp

from multiprocessing import shared_memory

# ---------- top of file (after imports) ----------
_SHM_HANDLES = []          # global registry to keep blocks alive
# -------------------------------------------------



def _to_shm(ndarray):
    shm = shared_memory.SharedMemory(create=True, size=ndarray.nbytes)
    view = np.ndarray(ndarray.shape, dtype=ndarray.dtype, buffer=shm.buf)
    view[:] = ndarray[:]
    return shm, view


def _init_solve_pool_shm(name_base, shape_base, dtype_base,
                         name_rf,   shape_rf,   dtype_rf,
                         *idx_pack_and_pat):
    import os, numpy as np
    from multiprocessing import shared_memory
    global base2d, rf, _SHM_HANDLES
    global top_idx, bot_idx, lef_idx, rit_idx
    global toplef_idx, toprit_idx, botlef_idx, botrit_idx, bord_idx
    global patsize

    # split out indices and patsize
    *idx_pack, pat = idx_pack_and_pat
    (top_idx, bot_idx, lef_idx, rit_idx,
     toplef_idx, toprit_idx, botlef_idx, botrit_idx,
     bord_idx) = idx_pack
    patsize = np.int32(pat)

    shm_b  = shared_memory.SharedMemory(name=name_base)
    shm_rf = shared_memory.SharedMemory(name=name_rf)
    _SHM_HANDLES.extend([shm_b, shm_rf])

    base2d = np.ndarray(shape_base, dtype=dtype_base, buffer=shm_b.buf)
    rf     = np.ndarray(shape_rf,   dtype=dtype_rf,   buffer=shm_rf.buf)

    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"


# ------------------------------------------------------------------
#  Initializer for the second ProcessPool (compare step)
# ------------------------------------------------------------------
def _init_compare_pool(_compare3d, _base_flat, _basediff, _pat, _base_min_nz,
                       _dropout_weights, _dropout_support_counts,
                       _dropout_robust, _dropout_zero_weight,
                       _min_signal_pixels, _dropout_tolerance,
                       _core_gate, _core_fraction, _min_core_overlap,
                       _source_contrast_gate, _min_source_to_target_range_ratio):
    global compare3d, rf
    global basediff, RP, unfold, patsize, base_min_nz
    global dropout_weights, dropout_support_counts
    global dropout_robust, dropout_zero_weight, min_signal_pixels, dropout_tolerance
    global core_gate, core_fraction, min_core_overlap
    global source_contrast_gate, min_source_to_target_range_ratio
    compare3d   = _compare3d                 # (1,C,H,W), only the user-selected donor channels
    rf          = _base_flat                 # base/target patches, flattened as (N, P)
    basediff    = _basediff                  # dynamic per-patch similarity threshold, shape (P,)
    patsize     = np.int32(_pat)
    base_min_nz = _base_min_nz.astype(np.float32, copy=False)   # (P,)
    dropout_weights = _dropout_weights.astype(np.float32, copy=False)  # (N,P)
    dropout_support_counts = _dropout_support_counts.astype(np.int32, copy=False)  # (P,)
    dropout_robust = bool(_dropout_robust)
    dropout_zero_weight = np.float32(_dropout_zero_weight)
    min_signal_pixels = int(_min_signal_pixels)
    dropout_tolerance = np.float32(_dropout_tolerance)
    core_gate = bool(_core_gate)
    core_fraction = np.float32(_core_fraction)
    min_core_overlap = np.float32(_min_core_overlap)
    source_contrast_gate = bool(_source_contrast_gate)
    min_source_to_target_range_ratio = np.float32(_min_source_to_target_range_ratio)
    RP, unfold  = RP_pad2, unfold_p16

# ───────────────────────────── helper functions ────────────────────────────────
def _solve_chunk(hj_vec: np.ndarray):
    out = []
    for hj in hj_vec:
        out.append(_solve_one_plane(int(hj)))
    return out


def _chunks(n_planes, grainsize=512):
    for start in range(0, n_planes, grainsize):
        yield np.arange(start, min(start + grainsize, n_planes), dtype=np.int64)


def _clone(a):
    return a.copy()


def _unsqueeze(a, dim):
    return np.expand_dims(a, dim)


def _repeat(a, *reps):
    reps = tuple(int(r) for r in reps)
    if len(reps) > a.ndim:
        a = a.reshape((1,) * (len(reps) - a.ndim) + a.shape)
    elif len(reps) < a.ndim:
        reps = (1,) * (a.ndim - len(reps)) + reps
    return np.tile(a, reps)


def _ones_like(a, dtype=None):
    return np.ones_like(a, dtype=dtype or a.dtype)


def _zeros_like(a, dtype=None):
    return np.zeros_like(a, dtype=dtype or a.dtype)


def _cat(tensors, axis=0):
    return np.concatenate(tensors, axis=axis)


def _where(*args, **kwargs):
    return np.where(*args, **kwargs)


def _abs(x):
    return np.abs(x)


def _mean(x, axis=None):
    return np.mean(x, axis=axis)


def _reflection_pad2d(arr, pad=(2, 2, 2, 2)):
    l, r, t, b = pad
    return np.pad(
        arr,
        pad_width=((0, 0), (0, 0), (t, b), (l, r)),
        mode="reflect",
    )


def RP_pad2(x, pad=(2, 2, 2, 2)):
    return _reflection_pad2d(x, pad)


def _unfold4d(x, ksize):
    B, C, H, W = x.shape
    kH, kW     = ksize
    win        = np.lib.stride_tricks.sliding_window_view(x, (kH, kW), axis=(2, 3))
    out_h, out_w = win.shape[2:4]
    win        = win.transpose(0, 1, 4, 5, 2, 3)
    patches    = win.reshape(B, C * kH * kW, out_h * out_w)
    return patches


def unfold_p16(x):
    """Unfold with (patsize+4, patsize+4) kernel."""
    return _unfold4d(x, (patsize + 4, patsize + 4))


def _fold4d(patches, output_size, ksize):
    B, CK2, L  = patches.shape
    kH, kW     = ksize
    C          = CK2 // (kH * kW)
    H, W       = output_size
    out        = np.zeros((B, C, H, W), dtype=patches.dtype)
    counter    = np.zeros_like(out)

    patches = patches.reshape(B, C, kH, kW, L)
    idx = 0
    for i in range(H - kH + 1):
        for j in range(W - kW + 1):
            out[:, :, i:i+kH, j:j+kW]     += patches[..., idx]
            counter[:, :, i:i+kH, j:j+kW] += 1
            idx += 1
    counter[counter == 0] = 1
    return out / counter




def _inflate_cost(curcost4d, mask_a2d, mask_b2d, big):
    h, w = mask_a2d.shape
    flat = curcost4d.reshape(h * w, h * w)
    rows = np.flatnonzero(mask_a2d.ravel())
    cols = np.flatnonzero(mask_b2d.ravel())
    n = min(len(rows), len(cols))
    if n:
        flat[rows[:n], cols[:n]] = big


# ░░░░░░░░░░░░░░░░░░░ constants ░░░░░░░░░░░░░░░░░░
FLOAT32_MAX      = np.float32(np.finfo(np.float32).max)
FLOAT32_MAX_SQRT = np.sqrt(FLOAT32_MAX)
FLOAT32_MAX_4RT  = np.sqrt(np.sqrt(FLOAT32_MAX))
FLOAT32_MAX_8RT  = np.sqrt(np.sqrt(np.sqrt(FLOAT32_MAX)))
FLOAT32_MIN      = np.float32(np.finfo(np.float32).tiny)
DEFAULT_PATSIZE  = 24
patsize          = np.int32(DEFAULT_PATSIZE)
# ----- Brightness-shift normalization radius -----
NORM_RADIUS = 2.5  # true Euclidean pixel radius; center excluded in footprint

# Dropout-robust similarity defaults.
# Target-channel zeros are often missing bleed-through rather than true evidence
# that the donor channel is different. A small nonzero weight preserves a weak
# background penalty while preventing zero-heavy patches from dominating compdiff.
DEFAULT_DROPOUT_ROBUST = True
DEFAULT_DROPOUT_ZERO_WEIGHT = 0.05
DEFAULT_MIN_SIGNAL_PIXELS = 4
DEFAULT_DROPOUT_TOLERANCE = 1.25

# Additional anti-over-removal guard:
# Dropout mode intentionally down-weights target-channel zeros, but that can
# make unrelated donor signal outside the target object too cheap. The bright
# core gate requires the brightest part of the target patch to overlap the
# brightest part of the selected donor patch before a patch can be removed.
DEFAULT_CORE_GATE = True
DEFAULT_CORE_FRACTION = 0.20
DEFAULT_MIN_CORE_OVERLAP = 0.60

# Extra anti-false-positive guard. Local brightness normalization can scale a
# very low-contrast source/background patch up to match a much higher-contrast
# target patch. That is a common false-positive mode for broad smooth signal.
# Require the selected source channel to have at least a small fraction of the
# target patch's raw dynamic range before it is allowed to remove that target
# patch. True spillover source channels are usually at least this structured/
# contrasted relative to the dimmer spillover target.
DEFAULT_SOURCE_CONTRAST_GATE = True
DEFAULT_MIN_SOURCE_TO_TARGET_RANGE_RATIO = 0.10


def _set_patsize(p):
    """Set global patch size (int) everywhere."""
    global patsize
    patsize = np.int32(int(p))



def _disk_footprint(R: float) -> np.ndarray:
    """Boolean disk footprint of (possibly non-integer) radius R with center excluded."""
    R_float = max(1.0, float(R))   # real radius used in distance test
    R_int   = int(R_float)         # integer half-size of the footprint (same as old code)

    yy, xx = np.ogrid[-R_int:R_int+1, -R_int:R_int+1]
    disk = (xx*xx + yy*yy) <= (R_float * R_float)
    disk[R_int, R_int] = False  # exclude center
    return disk

def _process_compare_channel(ow: int) -> np.ndarray:
    # Extract patch stack for this user-selected donor channel.
    frame = compare3d[:, ow:ow+1, :, :]    # (1,1,H,W)
    curcomp = RP(frame)                    # reflect pad
    curcomp = unfold(curcomp)              # (1,(p+4)^2,P)
    curcomp = curcomp.reshape(
        -1, patsize+4, patsize+4, curcomp.shape[-1]
    )[:, 2:-2, 2:-2, :]                    # (1,p,p,P)

    # Shapes now: (1, patsize, patsize, P)
    cur = curcomp[0, :, :, :].astype(np.float32)  # (p,p,P)
    H, W, P = cur.shape
    N = H * W

    # 'rf' holds the target/base patches flattened as (N, P).
    base_flat = rf.astype(np.float32, copy=False)
    if base_flat.shape != (N, P):
        raise ValueError(f"Shape mismatch: base_flat {base_flat.shape} vs cur {(N, P)}")

    cur_flat = cur.reshape(N, P)

    eligible = _donor_gate(base_flat, cur_flat, base_min_nz, dropout_support_counts)
    compdiff = _donor_difference(base_flat, cur_flat, base_min_nz, dropout_weights)
    threshold = basediff * dropout_tolerance if dropout_robust else basediff
    return np.flatnonzero(eligible & (compdiff < threshold))


def _donor_gate(base_flat, cur_flat, base_min_nz, dropout_support_counts):
    P = base_flat.shape[1]
    enough_signal = dropout_support_counts >= int(min_signal_pixels) if dropout_robust else np.ones(P, dtype=bool)
    cur_flat_nonzero = np.where(cur_flat > 0, cur_flat, np.inf)
    cur_min_nz = cur_flat_nonzero.min(axis=0)             # (P,)
    cur_min_nz[~np.isfinite(cur_min_nz)] = 0.0
    cur_min_nz = cur_min_nz.astype(np.float32)

    # Extra protection against the main false-positive mode of dropout-robust
    # matching. Because target-channel zeros are deliberately weak evidence,
    # an unrelated donor object can otherwise be locally scaled to match a
    # small target object while donor-only bright pixels are mostly ignored.
    #
    # The gate is asymmetric by design: it asks whether the bright core of the
    # target patch is explained by the bright core of the selected donor patch.
    # It does NOT require all donor-bright pixels to be present in the target,
    # because true bleed-through can be dimmer and more incomplete than the
    # source donor channel.
    if dropout_robust and core_gate and (min_core_overlap > 0):
        base_max = base_flat.max(axis=0).astype(np.float32)       # (P,)
        cur_max  = cur_flat.max(axis=0).astype(np.float32)        # (P,)

        bf = np.float32(core_fraction)
        bf = np.minimum(np.maximum(bf, np.float32(0.0)), np.float32(1.0))

        base_thr = base_min_nz + bf * np.maximum(base_max - base_min_nz, np.float32(0.0))
        cur_thr  = cur_min_nz  + bf * np.maximum(cur_max  - cur_min_nz,  np.float32(0.0))

        base_core = (base_flat > 0) & (base_flat >= base_thr.reshape(1, P))
        cur_core  = (cur_flat  > 0) & (cur_flat  >= cur_thr.reshape(1, P))

        base_core_count = base_core.sum(axis=0).astype(np.float32)
        core_overlap_count = (base_core & cur_core).sum(axis=0).astype(np.float32)

        core_overlap = core_overlap_count / np.maximum(base_core_count, np.float32(1.0))
        core_ok = (base_core_count > 0) & (core_overlap >= min_core_overlap)
    else:
        core_ok = np.ones(P, dtype=bool)

    # Additional source/background guard. This prevents a nearly flat or very
    # low-contrast selected source channel from being scaled up by the local
    # brightness normalization and then removing a much higher-contrast target
    # patch. The check is intentionally simple and scale-free: compare raw
    # within-patch dynamic ranges before any baseline shift or normalization.
    if source_contrast_gate and (min_source_to_target_range_ratio > 0):
        base_range = (base_flat.max(axis=0) - base_flat.min(axis=0)).astype(np.float32)
        cur_range  = (cur_flat.max(axis=0)  - cur_flat.min(axis=0)).astype(np.float32)
        contrast_ok = cur_range >= (np.float32(min_source_to_target_range_ratio) * base_range)
    else:
        contrast_ok = np.ones(P, dtype=bool)

    return enough_signal & core_ok & contrast_ok


def _donor_difference(base_flat, cur_flat, base_min_nz, dropout_weights):
    N, P = base_flat.shape
    H = W = int(patsize)
    # Root both patches to the target/base patch's smallest non-zero value.
    target = base_min_nz                                  # (P,)

    base_min_all = base_flat.min(axis=0)                  # (P,)
    cur_min_all  = cur_flat.min(axis=0)                   # (P,)

    kB = target - base_min_all                            # (P,)
    kC = target - cur_min_all                             # (P,)

    base_shift = base_flat + kB                           # (N,P)
    cur_shift  = cur_flat  + kC                           # (N,P)

    base_shift_map = base_shift.reshape(H, W, P)
    cur_shift_map  = cur_shift.reshape(H, W, P)
    base_raw_map   = base_flat.reshape(H, W, P)

    eps = np.float32(1e-8)
    ratio = base_shift_map / (cur_shift_map + eps)

    # Estimate the donor->target scale from target-positive pixels only.
    # In zero-heavy bleed-through patches, using all pixels makes the median
    # scale collapse toward zero, which hides otherwise matching donor signal.
    if dropout_robust:
        valid_for_scale = (base_raw_map > 0) & np.isfinite(ratio)
        ratio2 = ratio.reshape(N, P)
        valid2 = valid_for_scale.reshape(N, P)

        # Default scale for patches with no usable target-positive pixels.
        # Compute medians only for columns that have at least one valid value so
        # zero-only patches do not emit noisy "All-NaN slice" warnings.
        patch_scale = np.ones(P, dtype=np.float32)
        valid_cols = valid2.any(axis=0)
        if np.any(valid_cols):
            ratio_valid = np.where(valid2[:, valid_cols], ratio2[:, valid_cols], np.nan)
            patch_scale[valid_cols] = np.nanmedian(ratio_valid, axis=0).astype(np.float32)

        bad_scale = ~np.isfinite(patch_scale)
        if np.any(bad_scale):
            patch_scale[bad_scale] = 1.0

        ratio_for_filter = np.where(valid_for_scale, ratio, patch_scale.reshape(1, 1, P))
    else:
        ratio_for_filter = ratio
        patch_scale = np.ones(P, dtype=np.float32)

    foot3d = _disk_footprint(NORM_RADIUS)[:, :, None]
    scale = median_filter(ratio_for_filter, footprint=foot3d, mode="reflect")

    # Keep rare division/median artifacts from creating absurd local multipliers.
    # This still allows strong donor attenuation, e.g. target bleed much dimmer
    # than the donor source channel.
    if dropout_robust:
        lo = np.maximum(patch_scale * np.float32(0.05), np.float32(0.0)).reshape(1, 1, P)
        hi = np.maximum(patch_scale * np.float32(20.0), np.float32(1e-6)).reshape(1, 1, P)
        scale = np.clip(scale, lo, hi)

    # Brightness-normalized donor patches, still on the shifted baseline.
    cur_norm = cur_shift_map * scale
    cur_norm_flat = cur_norm.reshape(N, P)

    # Donor-vs-target structural difference for each patch.
    if dropout_robust:
        compdiff = np.sum(dropout_weights * np.abs(base_shift - cur_norm_flat), axis=0)
    else:
        compdiff = np.sum(np.abs(base_shift - cur_norm_flat), axis=0)

    return compdiff

def _solve_one_plane(hj: int, rng=None):
    rng = np.random if rng is None else rng
    curpat = _clone(base2d[0, :, :, hj])
    curpat = _repeat(curpat, patsize+4, patsize+4, 1, 1)

    curcost          = _zeros_like(curpat)
    curcost[top_idx] = _abs(curpat[toprit_idx] - curpat[rit_idx]) + FLOAT32_MIN
    curcost[bot_idx] = _abs(curpat[botlef_idx] - curpat[lef_idx]) + FLOAT32_MIN
    curcost[lef_idx] = _abs(curpat[toplef_idx] - curpat[top_idx]) + FLOAT32_MIN
    curcost[rit_idx] = _abs(curpat[botrit_idx] - curpat[bot_idx]) + FLOAT32_MIN

    totcost = np.stack([curcost[top_idx],
                        curcost[bot_idx],
                        curcost[lef_idx],
                        curcost[rit_idx]])
    sort     = np.argsort(totcost, axis=0)
    maxcost, mincost, ndcost, rdcost = sort[3], sort[0], sort[1], sort[2]

    topmax = (_zeros_like(maxcost) + FLOAT32_MAX_8RT) * (maxcost == 0)
    botmax = (_zeros_like(maxcost) + FLOAT32_MAX_8RT) * (maxcost == 1)
    lefmax = (_zeros_like(maxcost) + FLOAT32_MAX_8RT) * (maxcost == 2)
    ritmax = (_zeros_like(maxcost) + FLOAT32_MAX_8RT) * (maxcost == 3)

    topmin = (mincost == 0).astype(np.float32)
    botmin = (mincost == 1).astype(np.float32)
    lefmin = (mincost == 2).astype(np.float32)
    ritmin = (mincost == 3).astype(np.float32)

    topnd = (ndcost == 0).astype(np.float32)
    botnd = (ndcost == 1).astype(np.float32)
    lefnd = (ndcost == 2).astype(np.float32)
    ritnd = (ndcost == 3).astype(np.float32)

    toprd = (rdcost == 0).astype(np.float32)
    botrd = (rdcost == 1).astype(np.float32)
    lefrd = (rdcost == 2).astype(np.float32)
    ritrd = (rdcost == 3).astype(np.float32)

    curcost[top_idx] = curcost[bot_idx] = curcost[lef_idx] = curcost[rit_idx] = 0

    curcost[top_idx] += topmax + topmin + topnd + toprd
    curcost[bot_idx] += botmax + botmin + botnd + botrd
    curcost[lef_idx] += lefmax + lefmin + lefnd + lefrd
    curcost[rit_idx] += ritmax + ritmin + ritnd + ritrd

    curcost[top_idx] += (rng.rand(curcost[top_idx].shape[0]) / 10).astype(np.float32)
    curcost[bot_idx] += (rng.rand(curcost[bot_idx].shape[0]) / 10).astype(np.float32)
    curcost[lef_idx] += (rng.rand(curcost[lef_idx].shape[0]) / 10).astype(np.float32)
    curcost[rit_idx] += (rng.rand(curcost[rit_idx].shape[0]) / 10).astype(np.float32)

    curcost[bord_idx] = FLOAT32_MAX_4RT

    rl1 = rf[0, :, :, hj] == 2
    rr1 = rf[1, :, :, hj] == 2
    rt1 = rf[2, :, :, hj] == 2
    rb1 = rf[3, :, :, hj] == 2

    if rl1.any():
        _inflate_cost(curcost, rf[0, :, :, hj] == 1, rl1, FLOAT32_MAX_SQRT)
    if rr1.any():
        _inflate_cost(curcost, rf[1, :, :, hj] == 1, rr1, FLOAT32_MAX_SQRT)
    if rt1.any():
        _inflate_cost(curcost, rf[2, :, :, hj] == 1, rt1, FLOAT32_MAX_SQRT)
    if rb1.any():
        _inflate_cost(curcost, rf[3, :, :, hj] == 1, rb1, FLOAT32_MAX_SQRT)

    curcost = curcost[1:-1, 1:-1, 1:-1, 1:-1]
    curpat  = curpat [1:-1, 1:-1, 1:-1, 1:-1]

    curcost = curcost.reshape(curcost.shape[0]*curcost.shape[1], -1)
    curpat  = curpat.reshape(curpat.shape[0]*curpat.shape[1], -1)

    curcost[curcost == 0] = FLOAT32_MAX
    row_ind, col_ind = linear_sum_assignment(curcost.astype(np.float32))

    newpat = _clone(curpat[0, :])
    newpat[row_ind] = curpat[0, col_ind]
    return hj, newpat.reshape(patsize+2, patsize+2)


def _safe_imwrite(path, array, **kwargs):
    try:
        imwrite(path, array, **kwargs)
    except ValueError as e:
        print("imwrite failed ({}). Retrying as float32 ...".format(e))
        imwrite(path, array.astype(np.float32), **kwargs)


# ---------- overexposed handling + inpaint ----------
def _zero_overexposed_for_run(base2d_f32, compare3d_f32, raw_u, check_idxs, verbose=False):
    """
    Zero saturated pixels for this run and return the saturation mask (H,W) or None.
    """
    dt = raw_u.dtype
    if not (np.issubdtype(dt, np.integer)):
        return None  # float images: no saturation concept, skip

    maxv = np.iinfo(dt).max
    check_idxs = np.unique(np.asarray(check_idxs, dtype=np.int64))
    if check_idxs.size == 0:
        return np.zeros(raw_u.shape[1:], dtype=bool)

    sat_any = (raw_u[check_idxs] == maxv).any(axis=0)  # (H,W) bool
    if sat_any.any():
        if verbose:
            print("ignore_overexposed: zeroing {} saturated pixels (dtype max = {})."
                  .format(int(sat_any.sum()), maxv))
        base2d_f32[0][sat_any] = 0.0
        compare3d_f32[:] = np.where(sat_any[None, :, :], 0.0, compare3d_f32)
    return sat_any


def _inpaint_with_k_median(arr2d, sat_mask, k=10):
    """
    Fill pixels that were zeroed by saturation handling using median of k nearest
    non-zero, non-saturated pixels in arr2d.
    - arr2d: float32 (H,W)
    - sat_mask: bool (H,W) with True where saturation was detected
    """
    if sat_mask is None:
        return arr2d
    height, width = arr2d.shape
    rows = max(1, 65536 // width)
    bands = range(0, height, rows)
    donors = targets = 0
    for y in bands:
        mask = sat_mask[y:y+rows]
        nonzero = arr2d[y:y+rows] != 0
        donors += np.count_nonzero(~mask & nonzero)
        targets += np.count_nonzero(mask & ~nonzero)
    if not targets:
        return arr2d
    if not donors:
        nz = arr2d[arr2d != 0]
        arr2d[sat_mask & (arr2d == 0)] = np.median(nz) if nz.size else 0
        return arr2d
    coordinates = np.empty((donors, 2), dtype=np.float64)
    values = np.empty(donors, dtype=np.float32)
    first = 0
    for y in bands:
        part = arr2d[y:y+rows]
        yy, xx = np.nonzero(~sat_mask[y:y+rows] & (part != 0))
        last = first + len(yy)
        coordinates[first:last, 0] = (yy + y).astype(np.float32)
        coordinates[first:last, 1] = xx.astype(np.float32)
        values[first:last] = part[yy, xx]
        first = last
    tree = cKDTree(coordinates)
    k_eff = int(min(k, donors))
    for y in bands:
        part = arr2d[y:y+rows]
        yy, xx = np.nonzero(sat_mask[y:y+rows] & (part == 0))
        if len(yy):
            points = np.column_stack((yy+y, xx)).astype(np.float32)
            indices = tree.query(points, k=k_eff)[1]
            part[yy, xx] = values[indices] if k_eff == 1 else np.median(values[indices], axis=1)
    return arr2d



# ─────────────────────────────────── main ───────────────────────────────────────
class _ImagePlanes:
    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.dtype = array.dtype

    def read(self, channel, y0, y1, x0, x1):
        return self.array[channel, y0:y1, x0:x1]

    def write(self, channel, y0, x0, array):
        h, w = array.shape
        self.array[channel, y0:y0+h, x0:x0+w] = array


class _TerminalPatchStream:
    def __init__(self, initial_state, patch, workers, positions):
        self.generator = np.random.RandomState()
        self.generator.set_state(initial_state)
        self.checkpoints = [initial_state]
        self.draws = 4 * (patch + 2)**2
        self.workers = workers
        self.stride = max(256, (positions + 1023) // 1024)
        self.advance_limit = max(1, (256 * 1024) // self.draws)
        self.position = 0

    def __call__(self, channel, global_index):
        chunk, within = divmod(int(global_index), 2048)
        position = (chunk // self.workers) * 2048 + within
        checkpoint = min(position // self.stride, len(self.checkpoints) - 1)
        if position < self.position or self.position < checkpoint * self.stride:
            self.generator.set_state(self.checkpoints[checkpoint])
            self.position = checkpoint * self.stride
        while self.position < position:
            following = min(position, self.position + self.advance_limit,
                            (self.position // self.stride + 1) * self.stride)
            self.generator.random_sample(self.draws * (following - self.position))
            self.position = following
            if following == len(self.checkpoints) * self.stride:
                self.checkpoints.append(self.generator.get_state())
        return self.generator.get_state()


def _terminal_selection(path, explicit_path, channels):
    matrix = np.zeros((channels, channels), np.float32)
    csv_path = (os.path.abspath(os.path.expanduser(explicit_path)) if explicit_path
                else os.path.splitext(path)[0] + ".csv")
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as source:
            values = np.genfromtxt(source, delimiter=",", skip_header=1,
                                   usecols=tuple(range(1, channels+1)))
        values = np.atleast_2d(values).astype(np.float32, copy=False)
        rows, cols = min(channels, values.shape[0]), min(channels, values.shape[1])
        matrix[:rows, :cols] = values[:rows, :cols]
        print("Using SpillOT/manual spillover CSV: {}".format(csv_path))
    except (OSError, UnicodeError, ValueError, IndexError) as error:
        print("SpillOT/manual spillover CSV could not be read:", csv_path, error,
              "\nProceeding with an empty matrix.")
    included = np.isclose(np.abs(matrix), 1.0, atol=1e-6)
    np.fill_diagonal(included, False)
    return included


def _clean_terminal_image(args, memory, scratch):
    from contextlib import ExitStack
    from pathlib import Path

    data = imread(args.image, out="memmap")
    is_rgb = data.ndim == 3 and data.shape[-1] == 3
    if is_rgb:
        data = np.moveaxis(data, -1, 0)
    if data.ndim == 2:
        data = data[None]
    if data.ndim != 3:
        raise ValueError("Expected a TIFF plane, a stack of channel planes, or an RGB image.")
    channels, height, width = data.shape
    target = None if args.channel is None else args.channel-1
    if target is not None and not 0 <= target < channels:
        raise ValueError("Channel must be between 1 and {}.".format(channels))
    selection = _terminal_selection(args.image, args.manual_csv, channels)
    targets = list(range(channels)) if target is None else [target]
    patch = args.patsize
    stem = os.path.splitext(args.image)[0]
    output_path = stem + ("_SpillOT.tif" if target is None else "_Channel_{}_SpillOT.tif".format(target+1))
    selected = [c for c in targets if selection[c].any()]
    source = _ImagePlanes(data)
    cancel = lambda: None
    tick = lambda amount: None
    start = time.monotonic()
    with ExitStack() as resources:
        if selected:
            minimum = data.min(axis=(1, 2))
            maximum = data.max(axis=(1, 2))
            float_minimum = minimum.astype(np.float32)
            offsets = np.where(float_minimum < 0, -float_minimum, np.float32(0))
            state = np.random.get_state()
            resources.callback(np.random.set_state, state)
            backend = memory.load_backend(Path(__file__).resolve())
            device_bytes = memory.native_device_bytes(patch, cancel)
            donor_count = max(int(selection[c].sum()) for c in selected)
            def plan(available_device):
                return memory.plan_memory(data.shape, data.dtype, patch, args.workers,
                                          device_bytes=available_device, donor_count=donor_count,
                                          terminal=True)
            allocation = plan(device_bytes)
            memory.configure_graph(backend, patch)
            native = None
            if allocation["engine"] == "native":
                try:
                    native = memory.make_native_backend(backend, patch, data.shape, minimum, maximum, cancel)
                except memory.NativeUnavailable:
                    pass
                if native is None:
                    allocation = plan(None)
            pool = None
            working = np.memmap(scratch/"channel.raw", dtype=np.float32, mode="w+",
                                shape=(1, height, width))
            resources.callback(working._mmap.close)
            result = _ImagePlanes(working)
        restored = np.memmap(scratch/"restored.raw", dtype=data.dtype, mode="w+",
                             shape=(len(targets), height, width))
        resources.callback(restored._mmap.close)
        for index, channel in enumerate(targets):
            print("\nSpillOT cleaning channel {}/{}".format(channel+1, channels), flush=True)
            donors = np.flatnonzero(selection[channel])
            if not len(donors):
                restored[index] = data[channel]
                continue
            channel_start = time.monotonic()
            saturation = None
            sat_count = 0
            if args.ignore_overexposed and np.issubdtype(data.dtype, np.integer):
                saturation, sat_count = memory.make_saturation_mask(
                    source, scratch/"saturation.raw", [channel, *donors],
                    min(512, allocation["tile_size"]), cancel)
                resources.callback(saturation.close)
            while True:
                stream = _TerminalPatchStream(state, patch, args.workers,
                                              (height-patch+1)*(width-patch+1))
                workers = allocation["workers"]
                if native is None and pool is None and workers > 1:
                    pool = resources.enter_context(cf.ProcessPoolExecutor(
                        max_workers=workers, mp_context=mp.get_context("spawn"),
                        initializer=memory._init_worker, initargs=(str(Path(__file__).resolve()), patch)))
                try:
                    for core in memory.tiles(height, width, allocation["tile_size"]):
                        common = (source, result, channel, donors, offsets, saturation, core,
                                  patch, allocation["batch_size"], stream, cancel, tick)
                        if native is None:
                            memory.process_core(backend, pool, *common)
                        else:
                            native.process_core(backend, workers, *common)
                    break
                except memory.NativeUnavailable:
                    if native is None:
                        raise
                    native = None
                    allocation = plan(None)
            if sat_count:
                sat_mask = np.memmap(saturation.path, dtype=np.bool_, mode="r", shape=(height, width))
                try:
                    _inpaint_with_k_median(working[0], sat_mask)
                finally:
                    sat_mask._mmap.close()
            if saturation is not None:
                saturation.close()
            for y0, y1, x0, x1 in memory.tiles(height, width, allocation["tile_size"]):
                restored[index, y0:y1, x0:x1] = memory.restore_dtype(
                    working[0,y0:y1,x0:x1], data.dtype, offsets[channel], minimum[channel], maximum[channel])
            print("    Done in {:.2f}s".format(time.monotonic()-channel_start), flush=True)
        if target is None:
            output = np.moveaxis(restored, 0, -1) if is_rgb else restored
        else:
            output = restored[0]
        staged = scratch/"output.tif"
        _safe_imwrite(staged, output, imagej=True)
        os.replace(staged, output_path)
    print("Saved SpillOT output -> {}".format(output_path))
    print("=== Total runtime {:.1f}s ===".format(time.monotonic()-start))


def _terminal_main():
    import argparse
    from pathlib import Path
    import tempfile

    parser = argparse.ArgumentParser(
        prog=os.path.basename(sys.argv[0]),
        description="SpillOT: structural patch-based spillover removal for TIFF stacks; optionally one channel.")
    parser.add_argument("image", help="Path to the input TIFF")
    parser.add_argument("channel", nargs="?", type=int, help="1-based channel to clean (omit for all channels)")
    parser.add_argument("-p", "--patsize", type=int, default=DEFAULT_PATSIZE,
                        help="Patch size (default: %(default)s)")
    parser.add_argument("--ignore_overexposed", action="store_true",
                        help="Zero saturated pixels during processing and inpaint them afterward.")
    parser.add_argument("--manual_csv", "--manual-csv", "--csv", dest="manual_csv",
                        help="Spillover CSV (default: <image>.csv). Missing CSVs leave channels unchanged.")
    parser.add_argument("-w", "--workers", type=int, default=1,
                        help="Worker count (default: %(default)s)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be an integer >= 1")
    if args.patsize < 1:
        parser.error("--patsize must be a positive integer")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import SpillOTMemory as memory

    with tempfile.TemporaryDirectory(prefix=".spillot-", dir=Path(args.image).absolute().parent) as directory:
        _clean_terminal_image(args, memory, Path(directory))


if __name__ == "__main__":
    mp.freeze_support()
    _terminal_main()
