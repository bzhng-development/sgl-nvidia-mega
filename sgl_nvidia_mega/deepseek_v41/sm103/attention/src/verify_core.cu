// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// The sparse attention of a verify step at attention TP4 (slot attn_verify_core): q-RoPE,
// attention, sink and merge in one launch, grid (chunks, rows), one cluster of `chunks`
// CTAs per row and 128 keys per CTA (chunk 0 the window, chunks 1-4 the 512 compressed
// keys; one CTA per row on window-only layers).
//
// Derived from vLLM's SparseMlaDecodeCute
// (vllm/models/deepseek_v41/nvidia/specialized_decode/attention/sparse_mla_cute.py at
// f943c94721): the cluster geometry, the chunk softmax with the statistics exchange beside
// the O MMAs, and the exchange of the partial outputs through the KV tile. Changed:
//   * the KV rows are SGLang's V4 layout (448 E4M3 with a UE8M0 per 64 values, then 64
//     BF16 RoPE values), kept in that form in shared memory. S applies the scales as the
//     MMA's A scale factors; O applies them through P, a P per 64-column tile relative to
//     the tile's largest scale. The RoPE columns run as BF16 MMAs;
//   * the query and P are BF16, each split into two E4M3 terms whose sum is the BF16 value
//     (the query to 2^-17 of its head's largest; P is split once and moved to each tile's
//     scale by its exponent, 0 below 2^-14 of the head's largest);
//   * a chunk whose keys an earlier kernel does not write is gathered before the
//     grid-dependency wait.
// Host side: ../verify_core.py.
//
// Build switches: VC_CHUNKS (5 or 1), VC_POS_INT64 (0/1).

#if !defined(VC_CHUNKS) || !defined(VC_POS_INT64)
#error "verify_core.cu: the launcher passes VC_CHUNKS and VC_POS_INT64"
#endif

#define VC_INF __uint_as_float(0x7F800000u)

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed int int32_t;
typedef unsigned long long uint64_t;
typedef signed long long int64_t;

#if VC_POS_INT64
typedef int64_t position_t;
#else
typedef int32_t position_t;
#endif

namespace {

constexpr int kChunks = VC_CHUNKS;
constexpr int kThreads = 128;
constexpr int kKeys = 128;  // per CTA
constexpr int kHeads = 16;
constexpr int kDim = 512;
constexpr int kNope = 448;
constexpr int kTiles = kNope / 64;  // columns sharing a scale
constexpr int kDataBytes = 576;
constexpr int kScaleBytes = 8;
constexpr int kKvBlocks = 5;  // 128-byte K blocks: E4M3 0-383, 384-447 (half used), BF16 RoPE
constexpr int kTmemCols = 256;
constexpr int kSfaCol = 32, kSfbCol = 48;  // beside S (32 columns); O reuses all
constexpr int kRopeCol = 224;         // O: 64 columns a block, 32 for tile 6, the RoPE part
constexpr int kPartBytes = kKeys * kHeads * 4;

static_assert(kChunks == 1 || kChunks == 5, "a window, or a window and 512 compressed keys");

struct Smem {
  alignas(1024) uint8_t kv[kKvBlocks][kKeys * 128];
  union {
    struct {
      uint8_t q8[4][2 * kHeads * 128];  // rows: 16 heads high term, 16 low
      uint8_t q16[kHeads * 128];        // the RoPE columns, BF16
      uint32_t sf_kv[4][128];           // UTCCP 32x128b order
      uint32_t sf_q[128];
      uint8_t p_shift[kTiles][kKeys];   // per key, 8 log2(the tile's largest scale / its own)
    };
    float score[kHeads][kKeys];
    struct {
      uint8_t p8[7 * 2 * kHeads * 128];  // rows by block: high terms, then low; tile, head
      uint8_t p16[2][kHeads * 128];     // the RoPE columns' P, BF16, 64 keys a block
    };
    uint16_t out[4][kHeads][kKeys];
  };
  float stat[4][kHeads];                 // chunk max, chunk sum, merge factor, sink
  float peer[kChunks][2][kHeads];        // each chunk's max and sum
  uint32_t top_scale[4][2];              // per warp: the tiles' largest scales
  uint64_t mma_done, stats_in, parts_in;
  uint32_t tmem;
};
static_assert(sizeof(Smem) <= 115712, "two CTAs per SM");
static_assert(sizeof(Smem) <= VC_SMEM_BYTES, "verify_core.py restates the shared-memory size");

__device__ __forceinline__ uint32_t Shared(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---- synchronization

__device__ __forceinline__ void GridWait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void ProxyFence() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void TcAfterSync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void TcBeforeSync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void ClusterArriveRelaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void ClusterArrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void ClusterWait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void MbarInit(uint64_t* bar) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(Shared(bar)) : "memory");
}
__device__ __forceinline__ void MbarExpect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(Shared(bar)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void MbarWait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tWAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(Shared(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ uint32_t Remote(const void* local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(Shared(local)), "r"(rank));
  return r;
}

// One thread of the calling warp. The compiler issues a tcgen05 instruction once per active
// thread unless it sees this guard.
__device__ __forceinline__ bool Elect() {
  uint32_t r;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.b32 %0, 1, 0, p;\n\t}"
               : "=r"(r));
  return r != 0;
}

// ---- loads and copies

__device__ __forceinline__ void CopyAsync16(void* dst, const uint8_t* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(Shared(dst)), "l"(src)
               : "memory");
}
template <int kPending>
__device__ __forceinline__ void CopyWait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}
__device__ __forceinline__ int32_t Load32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint4 Load128(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// ---- packed arithmetic

__device__ __forceinline__ uint32_t MulBf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t SubBf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t MaxU16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.u16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t PackBf16x2(float low, float high) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
  return r;
}
__device__ __forceinline__ uint32_t RoundBf16(float v) {
  return PackBf16x2(v, 0.0f) & 0xFFFFu;
}
__device__ __forceinline__ uint16_t ToE4m3x2(uint32_t v) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t Join16(uint16_t low, uint16_t high) {
  uint32_t r;
  asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(low), "h"(high));
  return r;
}
// Four BF16 values as two E4M3 terms: the top three stored mantissa bits, and the rest.
__device__ __forceinline__ void SplitE4m3(uint32_t a, uint32_t b, uint32_t& high, uint32_t& low) {
  const uint32_t ha = a & 0xFFF0FFF0u, hb = b & 0xFFF0FFF0u;
  high = Join16(ToE4m3x2(ha), ToE4m3x2(hb));
  low = Join16(ToE4m3x2(SubBf16x2(a, ha)), ToE4m3x2(SubBf16x2(b, hb)));
}
// Four non-negative E4M3 values, each divided by 2^(its byte of `shift` / 8); a result below
// E4M3's smallest normal is 0.
__device__ __forceinline__ uint32_t ShiftE4m3(uint32_t v, uint32_t shift) {
  const uint32_t moved = (v | 0x80808080u) - shift;
  const uint32_t kept = moved & ((moved & 0x78787878u) + 0x78787878u) & 0x80808080u;
  return moved & (kept - (kept >> 7));
}
__device__ __forceinline__ uint32_t WarpMaxU32(uint32_t v) {
  uint32_t r;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
  return r;
}

// ---- tcgen05

// A 128B-swizzled matrix in shared memory; `lbo` serves the MN-major reads.
__device__ __forceinline__ uint64_t Desc(const void* p, uint32_t lbo = 0) {
  return static_cast<uint64_t>((Shared(p) >> 4) & 0x3FFF) |
         (static_cast<uint64_t>(lbo >> 4) << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void CopyScales(uint32_t tmem, const void* p) {
  const uint64_t desc = static_cast<uint64_t>((Shared(p) >> 4) & 0x3FFF) |
                        (static_cast<uint64_t>(128 >> 4) << 32) | (1ull << 46);
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(desc)
               : "memory");
}
constexpr uint32_t kTransposeA = 1u << 15;
constexpr uint32_t Fp8(int n) { return (1u << 4) | ((n >> 3) << 17) | ((kKeys >> 4) << 24); }
constexpr uint32_t kBf16 = Fp8(kHeads) | (1u << 7) | (1u << 10);
// Scale factors: UE8M0, B's the word's byte 0, A's byte `block`.
constexpr uint32_t ScaledFp8(int block) {
  return ((2 * kHeads >> 3) << 17) | (1u << 23) | ((kKeys >> 7) << 27) |
         (static_cast<uint32_t>(block) << 29);
}

#define VC_MMA(name, kind)                                                                   \
  __device__ __forceinline__ void name(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,   \
                                       uint32_t accumulate) {                                \
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"                           \
                 "tcgen05.mma.cta_group::1.kind::" kind " [%0], %1, %2, %3, p;\n\t}" ::"r"(d), \
                 "l"(a), "l"(b), "r"(idesc), "r"(accumulate)                                 \
                 : "memory");                                                                \
  }
VC_MMA(MmaFp8, "f8f6f4")
VC_MMA(MmaBf16, "f16")
__device__ __forceinline__ void MmaScaledFp8(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                             uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.block32 "
      "[%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
      : "memory");
}
__device__ __forceinline__ void Commit(uint64_t* bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
          Shared(bar))
      : "memory");
}
__device__ __forceinline__ void TmemLoad16(uint32_t taddr, float (&r)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, "
      "%11, %12, %13, %14, %15}, [%16];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
        "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]),
        "=f"(r[14]), "=f"(r[15])
      : "r"(taddr)
      : "memory");
}
__device__ __forceinline__ void TmemLoadWait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ float ScaleValue(uint32_t code) {  // UE8M0
  return __uint_as_float(code == 0 ? 0x00400000u : code << 23);
}

struct Pool {
  const uint8_t* rows;
  int64_t page_stride;
  int page_shift;
  int tokens;
};

}  // namespace

// early: chunks an earlier kernel of the stream does not write are gathered before the
// grid-dependency wait (bit 0: the window, bit 1: the compressed keys).
// trigger: the dependents launch 0 at entry, 1 after the wait, 2 once S is issued.
extern "C" __global__ __launch_bounds__(kThreads, 2) void dsv41_verify_core(
    const uint16_t* q, int64_t q_stride, const float* freqs, const position_t* positions,
    const uint8_t* window_rows, int64_t window_page_stride, int window_page_shift,
    int window_tokens, const int32_t* window_indices, int64_t window_index_stride,
    int window_width, const int32_t* window_lengths, const uint8_t* extra_rows,
    int64_t extra_page_stride, int extra_page_shift, int extra_tokens,
    const int32_t* extra_indices, int64_t extra_index_stride, int extra_width,
    const int32_t* extra_lengths, const float* sink, uint16_t* output, float softmax_scale,
    int early, int trigger) {
  extern __shared__ __align__(1024) uint8_t shared_bytes[];
  Smem& s = *reinterpret_cast<Smem*>(shared_bytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunk = blockIdx.x, row = blockIdx.y;
  const int head = tid >> 3, part = tid & 7;  // 8 threads a head

  if (trigger == 0) LaunchDependents();
  if (tid == 0) {
    MbarInit(&s.mma_done);
    MbarInit(&s.stats_in);
    MbarInit(&s.parts_in);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // Written before the step: the position, the rotations and the sinks.
  const int64_t position = static_cast<int64_t>(positions[row]);
  const float sink_value = sink[tid & 15];
  float rotation[16];
  if (part >= 4) {
    const float* pairs = freqs + position * 64 + (part - 4) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = reinterpret_cast<const float4*>(pairs)[i];
      rotation[4 * i] = v.x;
      rotation[4 * i + 1] = v.y;
      rotation[4 * i + 2] = v.z;
      rotation[4 * i + 3] = v.w;
    }
  }
  __syncthreads();
  if constexpr (kChunks > 1) ClusterArriveRelaxed();  // peers write here after their wait

  const bool gather_early = (early >> (chunk == 0 ? 0 : 1)) & 1;
  uint4 query[8];
  auto load_query = [&]() {
    const uint16_t* source = q + row * q_stride + head * kDim + part * 16;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      query[2 * kb] = Load128(source + kb * 128);
      query[2 * kb + 1] = Load128(source + kb * 128 + 8);
    }
  };

  // 1. The gather: a key a thread; a row's 16-byte pieces over 8 lanes of its warp.
  if (!gather_early) {
    GridWait();
    if (trigger == 1) LaunchDependents();
  }
  const Pool pool = chunk == 0
                        ? Pool{window_rows, window_page_stride, window_page_shift, window_tokens}
                        : Pool{extra_rows, extra_page_stride, extra_page_shift, extra_tokens};
  const int at = chunk == 0 ? tid : (chunk - 1) * kKeys + tid;
  const int width = chunk == 0 ? window_width : extra_width;
  const int length = Load32((chunk == 0 ? window_lengths : extra_lengths) + row);
  const int index = Load32((chunk == 0 ? window_indices + row * window_index_stride
                                       : extra_indices + row * extra_index_stride) +
                           min(at, width - 1));
  if (!gather_early) load_query();
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                     Shared(&s.tmem)),
                 "r"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  const bool valid = at < width && at < length && index >= 0 && index < pool.tokens;
  const uint8_t* data = nullptr;
  uint2 scales = make_uint2(0x7F7F7F7Fu, 0x7F7F7F7Fu);
  if (valid) {
    const uint8_t* page = pool.rows + (index >> pool.page_shift) * pool.page_stride;
    const int slot = index & ((1 << pool.page_shift) - 1);
    data = page + slot * kDataBytes;
    scales = *reinterpret_cast<const uint2*>(page + ((int64_t)kDataBytes << pool.page_shift) +
                                             slot * kScaleBytes);
  }
  {
    const int piece = lane & 7;
    const uint8_t* source[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      source[i] = reinterpret_cast<const uint8_t*>(
          __shfl_sync(0xFFFFFFFFu, reinterpret_cast<unsigned long long>(data), 4 * i + (lane >> 3)));
    }
    auto gather = [&](int kb, int bytes, int pieces) {
      if (piece < pieces) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int key = warp * 32 + 4 * i + (lane >> 3);
          uint8_t* dst = &s.kv[kb][key * 128 + ((piece ^ (key & 7)) << 4)];
          if (source[i] != nullptr) {
            CopyAsync16(dst, source[i] + bytes + piece * 16);
          } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
          }
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    gather(0, 0, 8);
    gather(1, 128, 8);
    gather(2, 256, 8);
    gather(3, 384, 4);
    gather(4, 448, 8);
  }

  // 2. The query: BF16 with RoPE on its last 64 columns, a power of two per head taking its
  // largest E4M3 column to [128, 256).
  if (gather_early) {
    GridWait();
    if (trigger == 1) LaunchDependents();
    load_query();
  }
  uint32_t words[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    words[4 * i] = query[i].x;
    words[4 * i + 1] = query[i].y;
    words[4 * i + 2] = query[i].z;
    words[4 * i + 3] = query[i].w;
  }
  uint32_t largest = 0;
#pragma unroll
  for (int i = 0; i < 24; ++i) largest = MaxU16x2(largest, words[i] & 0x7FFF7FFFu);
  if (part < 4) {
#pragma unroll
    for (int i = 24; i < 32; ++i) largest = MaxU16x2(largest, words[i] & 0x7FFF7FFFu);
  }
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    largest = MaxU16x2(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
  }
  const uint32_t exponent = max(max(largest >> 16, largest & 0xFFFFu) >> 7, 8u);
  const uint32_t q_scale = ((261u - exponent) << 7) * 0x00010001u;
  const float q_unscale = __uint_as_float((exponent - 7u) << 23);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    if (kb < 3 || part < 4) {
      uint32_t high[4], low[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        SplitE4m3(MulBf16x2(words[8 * kb + 2 * i], q_scale),
                  MulBf16x2(words[8 * kb + 2 * i + 1], q_scale), high[i], low[i]);
      }
      const int slot = head * 128 + ((part ^ (head & 7)) << 4);
      *reinterpret_cast<uint4*>(&s.q8[kb][slot]) = make_uint4(high[0], high[1], high[2], high[3]);
      *reinterpret_cast<uint4*>(&s.q8[kb][kHeads * 128 + slot]) =
          make_uint4(low[0], low[1], low[2], low[3]);
    } else {
      uint32_t roped[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = __uint_as_float(words[24 + i] << 16);
        const float y = __uint_as_float(words[24 + i] & 0xFFFF0000u);
        const float c = rotation[2 * i], sn = rotation[2 * i + 1];
        roped[i] = MulBf16x2(PackBf16x2(__fmaf_rn(x, c, -__fmul_rn(y, sn)),
                                        __fmaf_rn(x, sn, __fmul_rn(y, c))),
                             q_scale);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int slot = head * 128 + ((((part - 4) * 2 + i) ^ (head & 7)) << 4);
        *reinterpret_cast<uint4*>(&s.q16[slot]) =
            make_uint4(roped[4 * i], roped[4 * i + 1], roped[4 * i + 2], roped[4 * i + 3]);
      }
    }
  }
  // The keys' scales: S's scale factors (a byte per 32 columns) and the tiles' largest.
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const uint32_t pair = ((kb < 2 ? scales.x : scales.y) >> (16 * (kb & 1))) & 0xFFFFu;
    s.sf_kv[kb][lane * 4 + warp] = (pair & 0xFFu) * 0x0101u | (pair >> 8) * 0x01010000u;
  }
  s.sf_q[tid] = 0x7F7F7F7Fu;
  {
    uint32_t top[2] = {0, 0};
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      const uint32_t code = ((t < 4 ? scales.x : scales.y) >> (8 * (t & 3))) & 0xFFu;
      top[t >> 2] |= WarpMaxU32(valid ? code : 0u) << (8 * (t & 3));
    }
    if (lane == 0) {
      s.top_scale[warp][0] = top[0];
      s.top_scale[warp][1] = top[1];
    }
  }

  // 3. S = KV x Q^T (keys on M), a K block as soon as its rows landed. Columns 0-15 take the
  // query's high term and the RoPE part, 16-31 the low term.
  uint32_t tmem = 0;
  auto issue_scores = [&](int kb) {
    ProxyFence();
    __syncthreads();
    if (kb == 0) tmem = s.tmem;
    if (warp != 0 || !Elect()) return;
    TcAfterSync();
    if (kb == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) CopyScales(tmem + kSfaCol + 4 * i, s.sf_kv[i]);
      CopyScales(tmem + kSfbCol, s.sf_q);
    }
#pragma unroll
    for (int k = 0; k < (kb == 3 ? 2 : 4); ++k) {
      if (kb < 4) {
        MmaScaledFp8(tmem, Desc(&s.kv[kb][32 * k]), Desc(&s.q8[kb][32 * k]), ScaledFp8(k),
                     tmem + kSfaCol + 4 * kb, tmem + kSfbCol, kb + k > 0);
      } else {
        MmaBf16(tmem, Desc(&s.kv[4][32 * k]), Desc(&s.q16[32 * k]), kBf16, 1);
      }
    }
    if (kb == 4) Commit(&s.mma_done);
  };
  CopyWait<4>();
  issue_scores(0);
  CopyWait<3>();
  issue_scores(1);
  CopyWait<2>();
  issue_scores(2);
  CopyWait<1>();
  issue_scores(3);
  CopyWait<0>();
  issue_scores(4);
  if (trigger == 2) LaunchDependents();

  uint32_t top_scale[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    uint32_t top = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      top = max(top, (s.top_scale[w][t >> 2] >> (8 * (t & 3))) & 0xFFu);
    }
    top_scale[t] = top;
    const uint32_t code = ((t < 4 ? scales.x : scales.y) >> (8 * (t & 3))) & 0xFFu;
    s.p_shift[t][tid] = valid ? static_cast<uint8_t>(8 * min(top - code, 15u)) : 0;
  }
  if (tid < kHeads) s.stat[3][tid] = __fmul_rn(sink_value, 1.4426950408889634f);

  // 4. The chunk's softmax in base 2: scores by key a thread, transposed to 8 threads a head.
  MbarWait(&s.mma_done, 0);
  TcAfterSync();
  float high[16], low[16];
  const uint32_t tmem_warp = tmem + (static_cast<uint32_t>(warp * 32) << 16);
  TmemLoad16(tmem_warp, high);
  TmemLoad16(tmem_warp + 16, low);
  TmemLoadWait();
#pragma unroll
  for (int h = 0; h < kHeads; ++h) s.score[h][tid] = valid ? high[h] + low[h] : (-VC_INF);
  __syncthreads();
  float value[16];
  uint4 p_shift[kTiles];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = reinterpret_cast<const float4*>(&s.score[head][part * 16])[i];
    value[4 * i] = v.x;
    value[4 * i + 1] = v.y;
    value[4 * i + 2] = v.z;
    value[4 * i + 3] = v.w;
  }
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    p_shift[t] = *reinterpret_cast<const uint4*>(&s.p_shift[t][part * 16]);
  }
  __syncthreads();  // P takes the scores' and the scales' memory
  const float to_log2 = q_unscale * softmax_scale * 1.4426950408889634f;
  float peak = (-VC_INF);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    value[i] = __fmul_rn(value[i], to_log2);
    peak = fmaxf(peak, value[i]);
  }
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, offset));
  }
  const float base = peak == (-VC_INF) ? 0.0f : peak;
  float total = 0.0f;
  uint32_t p[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    value[i] = exp2f(value[i] - base);
    total += value[i];
  }
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xFFFFFFFFu, total, offset);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = PackBf16x2(value[2 * i] * 256.0f, value[2 * i + 1] * 256.0f);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int slot = head * 128 + ((((part & 3) * 2 + i) ^ (head & 7)) << 4);
    *reinterpret_cast<uint4*>(&s.p16[part >> 2][slot]) =
        make_uint4(p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]);
  }
  if (part == 0) {
    s.stat[0][head] = peak;
    s.stat[1][head] = total;
  }

  uint32_t high_p[4], low_p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) SplitE4m3(p[2 * i], p[2 * i + 1], high_p[i], low_p[i]);
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    const uint4 d = p_shift[t];
    const int line = ((t >> 1) * 4 + (t & 1)) * kHeads + head;
    const int slot = line * 128 + ((part ^ (head & 7)) << 4);
    *reinterpret_cast<uint4*>(&s.p8[slot]) =
        make_uint4(ShiftE4m3(high_p[0], d.x), ShiftE4m3(high_p[1], d.y),
                   ShiftE4m3(high_p[2], d.z), ShiftE4m3(high_p[3], d.w));
    *reinterpret_cast<uint4*>(&s.p8[slot + (t < 6 ? 2 : 1) * kHeads * 128]) =
        make_uint4(ShiftE4m3(low_p[0], d.x), ShiftE4m3(low_p[1], d.y),
                   ShiftE4m3(low_p[2], d.z), ShiftE4m3(low_p[3], d.w));
  }
  ProxyFence();
  __syncthreads();

  // 5. O^T = V^T x P^T on the same KV tile, MN-major. Block j's 128 rows are two scale tiles,
  // each with its own P: N = 64 holds both tiles' high terms, then the low ones, and a row
  // uses the 32 columns of its tile. The last block is the E4M3 tile 6 (N = 32) and, in rows
  // 64-127, the RoPE columns.
  if (warp == 0 && Elect()) {
    TcAfterSync();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        MmaFp8(tmem + 64 * j, Desc(&s.kv[j][k * 32 * 128], kKeys * 128),
               Desc(&s.p8[j * 4 * kHeads * 128 + 32 * k]),
               Fp8(j < 3 ? 4 * kHeads : 2 * kHeads) | kTransposeA, k > 0);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      // a stride of 0 between the 64-row halves: both read the 64 BF16 columns
      MmaBf16(tmem + kRopeCol, Desc(&s.kv[4][k * 16 * 128], 0), Desc(&s.p16[k >> 2][32 * (k & 3)]),
              kBf16 | kTransposeA, k > 0);
    }
    Commit(&s.mma_done);
  }

  // 6. Beside them, on warp 1: the chunks' statistics and this chunk's share of the softmax.
  if constexpr (kChunks > 1) ClusterWait();
  if (warp == 1) {
    const float v = s.stat[lane >> 4][lane & 15];
    if constexpr (kChunks > 1) {
      if (lane == 0) MbarExpect(&s.stats_in, sizeof(s.peer));
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        asm volatile(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
                Remote(&s.peer[chunk][lane >> 4][lane & 15], c)),
            "r"(__float_as_uint(v)), "r"(Remote(&s.stats_in, c))
            : "memory");
      }
      MbarWait(&s.stats_in, 0);
    } else {
      s.peer[0][lane >> 4][lane & 15] = v;
      __syncwarp();
    }
    if (lane < kHeads) {
      const float own = s.stat[0][lane], sunk = s.stat[3][lane];
      float top = sunk;
#pragma unroll
      for (int c = 0; c < kChunks; ++c) top = fmaxf(top, s.peer[c][0][lane]);
      if (fabsf(top) == VC_INF) top = 0.0f;
      float denominator = exp2f(sunk - top);
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        denominator = __fmaf_rn(exp2f(s.peer[c][0][lane] - top), s.peer[c][1][lane], denominator);
      }
      s.stat[2][lane] = own != (-VC_INF) && sunk != VC_INF && denominator > 0.0f
                            ? exp2f(own - top) / denominator * (1.0f / 256.0f)
                            : 0.0f;
    }
  }

  // 7. The partial outputs: thread tid holds column 128 j + tid of every head.
  MbarWait(&s.mma_done, 1);
  TcAfterSync();
  __syncthreads();
  if constexpr (kChunks > 1) ClusterArrive();  // peers may write into the KV tile
  float o[4][16];
  float o_low[4][16];
  const uint32_t tile_col = tmem_warp + (warp >= 2 ? kHeads : 0);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    TmemLoad16(tile_col + 64 * j, o[j]);
    TmemLoad16(tile_col + 64 * j + 2 * kHeads, o_low[j]);
  }
  TmemLoad16(tmem_warp + (warp < 2 ? 192 : kRopeCol), o[3]);
  TmemLoad16(tmem_warp + 192 + kHeads, o_low[3]);
  TmemLoadWait();
  float factor[16];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) factor[h] = s.stat[2][h];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float unscale = j < 3 ? ScaleValue(top_scale[2 * j + (warp >> 1)])
                                : (warp < 2 ? ScaleValue(top_scale[6]) : 1.0f);
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      if (j < 3 || warp < 2) o[j][h] += o_low[j][h];
      o[j][h] *= factor[h] * unscale;
    }
  }

  uint16_t* out_row = output + static_cast<int64_t>(row) * kHeads * kDim;
  auto store_block = [&](int stage, int j) {
#pragma unroll
    for (int k = 0; k < kHeads * 16 / kThreads; ++k) {
      const int piece = k * kThreads + tid;
      const int h = piece >> 4, d = (piece & 15) * 8;
      *reinterpret_cast<uint4*>(out_row + h * kDim + j * 128 + d) =
          *reinterpret_cast<const uint4*>(&s.out[stage][h][d]);
    }
  };
  if constexpr (kChunks == 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int h = 0; h < kHeads; ++h) s.out[j][h][tid] = static_cast<uint16_t>(RoundBf16(o[j][h]));
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) store_block(j, j);
  } else {
    // Block j is summed by CTA j: the others send it their part. A tile is 8 parts of
    // [head][column]; parts leave from 4 + j and arrive in 0-3, the senders in order.
    float(*parts)[kHeads][kKeys] = reinterpret_cast<float(*)[kHeads][kKeys]>(s.kv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j != chunk) {
#pragma unroll
        for (int h = 0; h < kHeads; ++h) parts[4 + j][h][tid] = o[j][h];
      }
    }
    ProxyFence();
    __syncthreads();
    if (tid == 0 && chunk < 4) MbarExpect(&s.parts_in, (kChunks - 1) * kPartBytes);
    ClusterWait();
    if (tid == 0) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j != chunk) {
          asm volatile(
              "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
              "[%0], [%1], %2, [%3];" ::"r"(Remote(parts[chunk > j ? chunk - 1 : chunk], j)),
              "r"(Shared(parts[4 + j])), "r"(kPartBytes), "r"(Remote(&s.parts_in, j))
              : "memory");
        }
      }
    }
    if (chunk < 4) {
      MbarWait(&s.parts_in, 0);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum = j == chunk ? o[j][h] : sum;
#pragma unroll
        for (int c = 0; c < kChunks - 1; ++c) sum += parts[c][h][tid];
        s.out[0][h][tid] = static_cast<uint16_t>(RoundBf16(sum));
      }
      __syncthreads();
      store_block(0, chunk);
    }
    // The copies read this CTA's parts: stay until every owner has them.
    ClusterArriveRelaxed();
    ClusterWait();
  }
  TcBeforeSync();
  __syncthreads();
  if (warp == 0) {
    TcAfterSync();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                 "r"(kTmemCols));
  }
}
