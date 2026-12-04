#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#ifdef SPILLOT_HOST_ONLY
#include <array>
#else
#include <cuda_runtime.h>
#include <math_constants.h>
#endif
#include <limits>
#include <thread>
#include <vector>
#ifdef _WIN32
#define SPILLOT_API extern "C" __declspec(dllexport)
#else
#define SPILLOT_API extern "C" __attribute__((visibility("default")))
#endif

SPILLOT_API const char spillot_assignment_license[] = R"LICENSE(
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


This code implements the shortest augmenting path algorithm for the
rectangular assignment problem.  This implementation is based on the
pseudocode described in pages 1685-1686 of:

    DF Crouse. On implementing 2D rectangular assignment algorithms.
    IEEE Transactions on Aerospace and Electronic Systems
    52(4):1679-1696, August 2016
    doi: 10.1109/TAES.2016.140952

Author: PM Larsen
)LICENSE";

static int solve(int n, const int *ptr, const int *col, const float *w,
                 int *match, int shiftmin) {
  std::vector<int> owner(n, -1), rem(n), pos(n), stamp(n, -1), removed(n, -1),
      ps(n, -1), rs(n, -1), path(n), frontier(n), pathcols(n), pindex(n);
  std::vector<double> u(n, 0), v(n, 0), dist(n);
  std::fill(match, match + n, -1);
  double offset = shiftmin ? *std::min_element(w, w + ptr[n]) : 0;
  for (int row = 0; row < n; row++) {

    int nrem = n, plen = 0, fsize = 0, i = row;
    double mv = 0;
    while (true) {
      if (std::abs(mv) > 1e31 || std::abs(u[i]) > 1e31)
        return 1;
      for (int k = ptr[i]; k < ptr[i + 1]; k++) {
        int j = col[k];
        if (removed[j] == row)
          continue;
        double d = mv + (double(w[k]) - offset) - u[i] - v[j];
        if (stamp[j] != row) {
          stamp[j] = row;
          frontier[fsize] = j;
          pindex[j] = fsize++;
          path[j] = i;
          dist[j] = d;
        } else if (d < dist[j]) {
          path[j] = i;
          dist[j] = d;
        }
      }
      int best = -1, order = 0;
      double low = INFINITY;

      for (int k = 0; k < fsize; k++) {
        int j = frontier[k];
        double val = dist[j];
        if (val > low)
          continue;
        int rank = ps[j] == row ? pos[j] : n - 1 - j;
        if (best < 0 || val < low ||
            (owner[j] == -1 && (owner[best] != -1 || rank > order)) ||
            (owner[j] != -1 && owner[best] != -1 && rank < order)) {
          low = val;
          best = j;
          order = rank;
        }
      }
      if (best < 0 || low > 1e31)
        return 1;
      mv = low;
      int last = --nrem;
      int endcol = rs[last] == row ? rem[last] : n - 1 - last;
      rem[order] = endcol;
      rs[order] = row;
      pos[endcol] = order;
      ps[endcol] = row;
      removed[best] = row;
      pathcols[plen++] = best;
      int fpos = pindex[best];
      int fj = frontier[--fsize];
      frontier[fpos] = fj;
      pindex[fj] = fpos;
      if (owner[best] != -1) {
        i = owner[best];
        continue;
      }
      u[row] += mv;
      for (int h = 0; h < plen; h++) {
        int j = pathcols[h];
        if (owner[j] != -1)
          u[owner[j]] += mv - dist[j];
        v[j] -= mv - dist[j];
        if (std::abs(v[j]) > 1e31)
          return 1;
      }
      int j = best;
      do {
        i = path[j];
        owner[j] = i;
        std::swap(match[i], j);
      } while (i != row);
      break;
    }
  }
  return 0;
}

#ifdef SPILLOT_HOST_ONLY
static constexpr int patch_side = 24;
static constexpr int patch_area = patch_side * patch_side;

static int reflected(int index) {
  if (index < 0)
    return -1 - index;
  if (index >= patch_side)
    return 2 * patch_side - 1 - index;
  return index;
}

using Footprint = std::array<std::array<uint16_t, 20>, patch_area>;
static const Footprint &median_footprint() {
  static const Footprint offsets = [] {
    Footprint result{};
    for (int i = 0; i < patch_area; ++i) {
      int count = 0;
      for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
          if ((dx || dy) && dx * dx + dy * dy <= 6)
            result[i][count++] = reflected(i / patch_side + dy) * patch_side +
                                 reflected(i % patch_side + dx);
    }
    return result;
  }();
  return offsets;
}

static float donor_score(const float *target, const float *donor, int stride,
                         const Footprint &footprint) {
  float target_min = INFINITY, donor_min = INFINITY, positive_min = INFINITY;
  for (int y = 0; y < patch_side; ++y)
    for (int x = 0; x < patch_side; ++x) {
      const size_t j = size_t(y) * stride + x;
      target_min = std::min(target_min, target[j]);
      donor_min = std::min(donor_min, donor[j]);
      if (target[j] > 0)
        positive_min = std::min(positive_min, target[j]);
    }
  if (positive_min == INFINITY)
    positive_min = 0;
  const float target_offset = positive_min - target_min;
  const float donor_offset = positive_min - donor_min;
  std::array<float, patch_area> ratios, valid_ratios;
  int valid = 0;
  for (int i = 0; i < patch_area; ++i) {
    const size_t j = size_t(i / patch_side) * stride + i % patch_side;
    float ratio = (target[j] + target_offset) / ((donor[j] + donor_offset) + 1e-8f);
    if (target[j] > 0 && std::isfinite(ratio)) {
      valid_ratios[valid++] = ratio;
      ratios[i] = ratio;
    } else
      ratios[i] = INFINITY;
  }
  float scale = 1.f;
  if (valid) {
    auto mid = valid_ratios.begin() + valid / 2;
    std::nth_element(valid_ratios.begin(), mid, valid_ratios.begin() + valid);
    scale = (valid % 2) ? *mid : (*std::max_element(valid_ratios.begin(), mid) + *mid) * .5f;
    if (!std::isfinite(scale))
      scale = 1.f;
  }
  std::replace(ratios.begin(), ratios.end(), float(INFINITY), scale);
  const float low = std::max(scale * .05f, 0.f);
  const float high = std::max(scale * 20.f, 1e-6f);
  float sum = 0;
  for (int i = 0; i < patch_area; ++i) {
    std::array<float, 20> neighbors;
    int below = 0, above = 0;
    for (int k = 0; k < 20; ++k) {
      neighbors[k] = ratios[footprint[i][k]];
      below += neighbors[k] < scale;
      above += neighbors[k] > scale;
    }
    float median = scale;
    if (below > 10 || above >= 10) {
      auto middle = neighbors.begin() + 10;
      std::nth_element(neighbors.begin(), middle, neighbors.end());
      median = *middle;
    }
    const float multiplier = std::min(high, std::max(low, median));
    const size_t j = size_t(i / patch_side) * stride + i % patch_side;
    float delta = (target[j] + target_offset) - (donor[j] + donor_offset) * multiplier;
    sum += std::abs(delta) * (target[j] > 0 ? 1.f : .05f);
  }
  return sum;
}

SPILLOT_API int diff(const float *data, const int *indices, float *out,
                     int pairs, int h, int w, int p, int nch, int target) {
  if (p != patch_side || w < p || h < p || target < 0 || target >= nch || pairs < 0)
    return 1;
  const size_t row = size_t(w - p + 1), positions = row * (h - p + 1);
  const size_t pixels = size_t(w) * h;
  const auto &footprint = median_footprint();
  for (int k = 0; k < pairs; ++k) {
    if (indices[k] < 0 || size_t(indices[k]) / positions >= size_t(nch))
      return 1;
    const size_t donor = size_t(indices[k]) / positions;
    const size_t origin = size_t(indices[k]) % positions;
    const size_t first = (origin / row) * w + origin % row;
    out[k] = donor_score(data + pixels * target + first, data + pixels * donor + first,
                         w, footprint);
  }
  return 0;
}
#else
__global__ void gate_kernel(const float *input, uint8_t *pass, int height,
                            int width, int patch, int channels, int target) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int d = blockIdx.z;
  if (x + patch > width || y + patch > height)
    return;
  const float *b = input + (target * height + y) * width + x;
  const float *v = input + (d * height + y) * width + x;
  float bmin = CUDART_INF_F, dmin = CUDART_INF_F, bpos = CUDART_INF_F,
        dpos = CUDART_INF_F;
  float bmax = -CUDART_INF_F, dmax = -CUDART_INF_F;
  int support = 0;
  for (int i = 0; i < patch; i++)
    for (int j = 0; j < patch; j++) {
      float a = b[i * width + j], e = v[i * width + j];
      if (!isfinite(a) || !isfinite(e)) {
        pass[(d * (height - patch + 1) + y) * (width - patch + 1) + x] = 1;
        return;
      }
      bmin = fminf(a, bmin);
      dmin = fminf(e, dmin);
      bmax = fmaxf(a, bmax);
      dmax = fmaxf(e, dmax);
      if (a > 0) {
        bpos = fminf(bpos, a);
        support++;
      }
      if (e > 0)
        dpos = fminf(dpos, e);
    }
  bool yes = false;
  if (support >= 4 && dmax - dmin >= .1f * (bmax - bmin)) {
    if (!isfinite(dpos))
      dpos = 0;
    float bt = bpos + .2f * fmaxf(bmax - bpos, 0.f);
    float dt = dpos + .2f * fmaxf(dmax - dpos, 0.f);
    int nb = 0, nbd = 0;
    for (int i = 0; i < patch; i++)
      for (int j = 0; j < patch; j++) {
        float a = b[i * width + j], e = v[i * width + j];
        if (a > 0 && a >= bt) {
          nb++;
          nbd += e > 0 && e >= dt;
        }
      }
    yes = nb > 0 && float(nbd) / float(nb) >= .6f;
  }
  pass[(d * (height - patch + 1) + y) * (width - patch + 1) + x] = yes;
}
SPILLOT_API int gate(const float *image, uint8_t *result, int h, int w, int p,
                     int n, int target) {
  float *im;
  uint8_t *res;
  size_t imagesize = sizeof(float) * h * w * n,
         mapsize = (h - p + 1) * (w - p + 1) * n;
  cudaError_t e;
  if ((e = cudaMalloc(&im, imagesize)) != cudaSuccess)
    return e;
  if ((e = cudaMalloc(&res, mapsize)) != cudaSuccess) {
    cudaFree(im);
    return e;
  }
  if ((e = cudaMemcpy(im, image, imagesize, cudaMemcpyHostToDevice)) ==
      cudaSuccess) {
    dim3 block(32, 4), grid((w - p + 32) / 32, (h - p + 4) / 4, n);
    gate_kernel<<<grid, block>>>(im, res, h, w, p, n, target);
    e = cudaMemcpy(result, res, mapsize, cudaMemcpyDeviceToHost);
  }
  cudaFree(im);
  cudaFree(res);
  return e;
}

__device__ int reflect(int i, int n) {
  if (i < 0)
    return -1 - i;
  if (i >= n)
    return n * 2 - 1 - i;
  return i;
}

__global__ void diff_kernel(const float *data, const int *indices,
                            float *output, int H, int W, int p, int target,
                            int n, int powersize) {
  extern __shared__ float work[];
  int i = blockIdx.x, offset = indices[i];
  int x = offset % (W - p + 1);
  int y = offset / (W - p + 1) % (H - p + 1);
  int d = offset / ((W - p + 1) * (H - p + 1));
  const float *a = data + ((target * H + y) * W + x),
              *b = data + ((d * H + y) * W + x);
  float *orig = work;
  float *shifted = orig + n;
  float *ratios = shifted + n;
  float *sortvals = ratios + n;
  float *tmp = sortvals + powersize;
  __shared__ float mins[3], scale;
  __shared__ int valid;
  int t = threadIdx.x;
  float am = CUDART_INF_F, bm = am, apos = am;
  for (int k = t; k < n; k += blockDim.x) {
    int q = k / p * W + k % p;
    float v = a[q], u = b[q];
    am = fminf(am, v);
    bm = fminf(bm, u);
    if (v > 0)
      apos = fminf(apos, v);
    orig[k] = v;
    shifted[k] = u;
  }
  tmp[t] = am;
  tmp[128 + t] = bm;
  tmp[256 + t] = apos;
  __syncthreads();
  for (int m = 64; m; m >>= 1) {
    if (t < m)
      for (int s = 0; s < 3; s++)
        tmp[128 * s + t] = fminf(tmp[128 * s + t], tmp[128 * s + t + m]);
    __syncthreads();
  }
  if (t == 0) {
    mins[0] = tmp[0];
    mins[1] = tmp[128];
    mins[2] = tmp[256] == CUDART_INF_F ? 0.f : tmp[256];
    valid = 0;
  }
  __syncthreads();
  int count = 0;
  for (int k = t; k < powersize; k += 128) {
    float val = CUDART_INF_F;
    if (k < n) {
      shifted[k] += mins[2] - mins[1];
      float r = (orig[k] + (mins[2] - mins[0])) / (shifted[k] + 1e-8f);
      if (orig[k] > 0 && isfinite(r)) {
        val = r;
        count++;
      }
      ratios[k] = val;
    }
    sortvals[k] = val;
  }
  atomicAdd(&valid, count);
  __syncthreads();
  for (int len = 2; len <= powersize; len *= 2) {
    for (int stride = len / 2; stride; stride /= 2) {
      for (int k = t; k < powersize / 2; k += 128) {
        int ia = (k / stride) * 2 * stride + k % stride, ib = ia + stride;
        float a = sortvals[ia], b = sortvals[ib];
        bool asc = (ia & len) == 0;
        sortvals[ia] = asc ? fminf(a, b) : fmaxf(a, b);
        sortvals[ib] = asc ? fmaxf(a, b) : fminf(a, b);
      }
      __syncthreads();
    }
  }
  if (t == 0) {
    scale = valid
                ? (valid & 1
                       ? sortvals[valid / 2]
                       : (sortvals[valid / 2 - 1] + sortvals[valid / 2]) * .5f)
                : 1.f;
    if (!isfinite(scale))
      scale = 1.f;
  }
  __syncthreads();
  for (int k = t; k < n; k += 128) {
    if (ratios[k] == CUDART_INF_F)
      ratios[k] = scale;
  }
  __syncthreads();
  for (int k = t; k < n; k += 128) {
    float local[20];
    int c = 0;
    for (int dy = -2; dy <= 2; dy++)
      for (int dx = -2; dx <= 2; dx++)
        if ((dx || dy) && dx * dx + dy * dy <= 6) {
          float v = ratios[reflect(k / p + dy, p) * p + reflect(k % p + dx, p)];
          int z = c;
          for (; z > 0 && local[z - 1] > v; z--)
            local[z] = local[z - 1];
          local[z] = v;
          c++;
        }
    float mult = fminf(fmaxf(local[10], fmaxf(.05f * scale, 0.f)),
                       fmaxf(20.f * scale, 1e-6f));
    float diff = (orig[k] + (mins[2] - mins[0])) - shifted[k] * mult;
    sortvals[k] = fabsf(diff) * (orig[k] > 0 ? 1.f : .05f);
  }
  __syncthreads();
  if (t == 0) {
    float sum = 0;
    for (int k = 0; k < n; k++)
      sum += sortvals[k];
    output[i] = sum;
  }
}
SPILLOT_API int diff(const float *data, const int *indices, float *out,
                     int pairs, int h, int w, int p, int nch, int target) {
  if (!pairs)
    return 0;
  int n = p * p, s = 1;
  while (s < n)
    s *= 2;
  int shared = (3 * n + s + 384) * sizeof(float);
  if (p < 4 || shared > 48000)
    return cudaErrorInvalidValue;
  float *in, *res;
  int *ids;
  size_t a = nch * h * w * sizeof(float), b = pairs * sizeof(int);
  cudaError_t e;
  if ((e = cudaMalloc(&in, a)) != cudaSuccess)
    return e;
  if ((e = cudaMalloc(&ids, b)) != cudaSuccess) {
    cudaFree(in);
    return e;
  }
  if ((e = cudaMalloc(&res, b)) == cudaSuccess) {
    if ((e = cudaMemcpy(in, data, a, cudaMemcpyHostToDevice)) == cudaSuccess &&
        (e = cudaMemcpy(ids, indices, b, cudaMemcpyHostToDevice)) ==
            cudaSuccess) {
      diff_kernel<<<pairs, 128, shared>>>(in, ids, res, h, w, p, target, n, s);
      e = cudaMemcpy(out, res, b, cudaMemcpyDeviceToHost);
    }
    cudaFree(res);
  }
  cudaFree(ids);
  cudaFree(in);
  return e;
}

__global__ void bounds_kernel(const float *a, float *out, int h, int w, int p) {
  int x = blockIdx.x * blockDim.x + threadIdx.x,
      y = blockIdx.y * blockDim.y + threadIdx.y;
  int oh = h - p - 1, ow = w - p - 1;
  if (x >= ow || y >= oh)
    return;
  const float *b = a + (y + 1) * w + x + 1;
  float bmin = CUDART_INF_F, bpos = CUDART_INF_F, dlo = CUDART_INF_F,
        dhi = CUDART_INF_F;
  for (int i = 0; i < p; i++)
    for (int j = 0; j < p; j++) {
      const float *z = b + i * w + j;
      float u = z[-w], v = z[w], l = z[-1], r = z[1];
      float zmin = fminf(fminf(u, v), fminf(l, r)),
            zmax = fmaxf(fmaxf(u, v), fmaxf(l, r));
      bmin = fminf(*z, bmin);
      if (*z > 0)
        bpos = fminf(*z, bpos);
      dlo = fminf(dlo, zmin);
      dhi = fminf(dhi, zmax);
    }
  if (bpos == CUDART_INF_F)
    bpos = 0;
  float lower = 0, upper = 0;
  for (int i = 0; i < p; i++)
    for (int j = 0; j < p; j++) {
      const float *z = b + i * w + j;
      float choices[4] = {z[-w], z[w], z[-1], z[1]};
      float mx = 0, mn = CUDART_INF_F, shifted = *z + (bpos - bmin);
      for (int k = 0; k < 4; k++) {
        float xx = choices[k] + (bpos - dhi), yy = choices[k] + (bpos - dlo);
        float lb = fmaxf(0.f, fmaxf(xx - shifted, shifted - yy)),
              ub = fmaxf(fabsf(xx - shifted), fabsf(yy - shifted));
        mn = fminf(mn, lb);
        mx = fmaxf(mx, ub);
      }
      float weight = *z > 0 ? 1.f : .05f;
      lower += weight * mn;
      upper += weight * mx;
    }
  out[y * ow + x] = 1.25f * lower;
  out[oh * ow + y * ow + x] = 1.25f * upper;
}
SPILLOT_API int bounds(const float *halo, float *out, int h, int w, int p) {
  float *input, *result;
  size_t is = h * w * sizeof(float),
         os = (h - p - 1) * (w - p - 1) * 2 * sizeof(float);
  cudaError_t e;
  if ((e = cudaMalloc(&input, is)) != cudaSuccess)
    return e;
  if ((e = cudaMalloc(&result, os)) == cudaSuccess) {
    if ((e = cudaMemcpy(input, halo, is, cudaMemcpyHostToDevice)) ==
        cudaSuccess) {
      dim3 block(32, 4), grid((w - p + 30) / 32, (h - p + 2) / 4);
      bounds_kernel<<<grid, block>>>(input, result, h, w, p);
      e = cudaMemcpy(out, result, os, cudaMemcpyDeviceToHost);
    }
    cudaFree(result);
  }
  cudaFree(input);
  return e;
}

SPILLOT_API uint64_t spillot_device_bytes() {
  size_t available = 0, total = 0;
  if (cudaMemGetInfo(&available, &total) != cudaSuccess)
    return 0;
  return available;
}
#endif

SPILLOT_API int batch_solve(int n, int m, int count, int workers,
                            const int *ptr, const int *col,
                            const float *weights, int *matches, int *statuses) {
  if (count <= 0)
    return 0;
  std::atomic<int> next(0);
  auto solve_pending = [&]() {
    for (;;) {
      int i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count)
        break;
      try {
        statuses[i] = solve(n, ptr, col, weights + size_t(i) * m,
                            matches + size_t(i) * n, 0);
      } catch (...) {
        statuses[i] = 1;
      }
    }
  };
  std::vector<std::thread> threads;
  try {
    for (int i = 1; i < std::min(workers, count); ++i)
      threads.emplace_back(solve_pending);
  } catch (...) {
  }
  solve_pending();
  for (auto &thread : threads)
    thread.join();
  return 1 + int(threads.size());
}
