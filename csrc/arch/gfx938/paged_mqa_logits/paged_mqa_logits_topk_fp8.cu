// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// Fused FP8 paged MQA logits + exact streaming TopK on gfx938 (BW1101).
// Eliminates full [B*next_n, L] FP32 logits HBM materialization and downstream TopK HBM scan
// via a zero-duplicate-compute strided-probe + read-only-threshold streaming pipeline:
//   - Short context (max_width <= topk): single-kernel bypass directly to out_indices.
//   - Moderate context (max_width <= 16384): 2-kernel L2-resident FP8 MLS scoring (8 KiB LDS,
//     7 CTAs/CU, coalesced w_res stores) + 1024-thread 2-pass LDS-compacting Radix Select.
//   - Long context (16K..1M+):
//       1) Stage 0A: scores 1/D strided pages per row (D in {1,2,4,8,16}) with 8 KiB LDS MLS
//          into a compact L2-resident probe buffer (no probe index array, no memset).
//       2) Stage 0B: 1024-thread 32 KiB LDS (2 CTAs/CU = 100% CU occupancy) 11-bit bank-spread
//          Radix Select with in-LDS compaction (2 full scans total in the common case) to emit
//          exact Top-K of the probed subset and freeze exact lower bound tau.
//       3) Stage 1: scores remaining (D-1)/D pages with read-only SGPR tau and 64-lane
//          register-coalesced wave buffering (30x-64x fewer global atomics, 256B coalesced stores),
//          discarding all tokens <= tau in registers (mathematically exact, 0 overflow on ties).
//       4) Stage 2: 1024-thread 2-pass LDS-compacting Radix Select over surviving L2 candidates,
//          with fused optional src_page_table transform and exact overflow fallback.

#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"

#include <algorithm>
#include <climits>

namespace deepgemm {

namespace {

// Per-row control metadata written by Stage 0B (no hipMemsetAsync required):
//   [0] = cand_count (initialized to K by Stage 0B, incremented by Stage 1)
//   [1] = tau (exact K-th largest ordered u32 of probed pages; read-only in Stage 1)
//   [2] = overflow flag (0 = ok, 1 = Stage 1 exceeded cand_cap)
//   [3] = done flag (0 = needs Stage 1+2, 1 = out_indices already written by Stage 0B)
constexpr int kTopkMetaStride = 4;

__host__ __device__ __forceinline__ int row_probe_shift(int valid_pages, int topk, int page_size) {
    const int64_t valid_tokens = int64_t(valid_pages) * page_size;
    const int64_t k = topk;
    if (valid_tokens <= 16384 || valid_tokens <= k * 2) return 0;
    if (valid_tokens <= 32768 || valid_tokens <= k * 4) return 1;
    if (valid_tokens <= 98304 || valid_tokens <= k * 8) return 2;
    if (valid_tokens <= 262144 || valid_tokens <= k * 16) return 3;
    return 4;
}

inline int64_t max_probe_tokens_for_width(int64_t max_pages, int topk, int page_size) {
    const int64_t max_tok = max_pages * page_size;
    if (max_tok <= 16384) return max_tok;
    int64_t worst = 16384;
    if (max_tok > 32768) worst = std::max<int64_t>(worst, std::min<int64_t>(max_tok, 98304) / 4 + page_size);
    if (max_tok > 98304) worst = std::max<int64_t>(worst, std::min<int64_t>(max_tok, 262144) / 8 + page_size);
    if (max_tok > 262144) worst = std::max<int64_t>(worst, ((max_pages + 15) / 16) * page_size);
    return std::min(max_tok, ((worst + page_size - 1) / page_size) * page_size);
}

// Stage-specialized compact argument structs (keep SGPRs <= 96 and VGPRs <= 104 for 7 CTAs/CU on gfx938).
struct PagedMqaTopkProbeArgs {
    const uint8_t* q;
    const uint8_t* kv;
    const float* weights;
    PagedMqaContext context;
    const int* row_starts;
    const int* table;
    uint32_t* probe_val;
    int64_t kv_stride;
    int64_t table_stride;
    int batch_size;
    int next_n;
    int table_cols;
    int topk;
    uint32_t buf_cap;
};

struct PagedMqaTopkStage1Args {
    const uint8_t* q;
    const uint8_t* kv;
    const float* weights;
    PagedMqaContext context;
    const int* row_starts;
    const int* table;
    uint32_t* row_meta;
    uint32_t* cand_val;
    int* cand_idx;
    int64_t kv_stride;
    int64_t table_stride;
    int batch_size;
    int next_n;
    int table_cols;
    int topk;
    uint32_t buf_cap;
};

struct PagedMqaTopkArgs {
    const uint8_t* q;
    const uint8_t* kv;
    const float* weights;
    PagedMqaContext context;
    const int* row_starts;
    const int* table;
    const int* src_page_table;
    int* out_indices;
    uint32_t* row_meta;
    uint32_t* probe_val;
    uint32_t* cand_val;
    int* cand_idx;
    int64_t kv_stride;
    int64_t table_stride;
    int64_t src_table_stride;
    int src_table_cols;
    int src_table_per_row;
    int batch_size;
    int next_n;
    int total_rows;
    int page_size;
    int page_shift;
    int table_cols;
    int topk;
    uint32_t probe_cap;
    uint32_t cand_cap;
};

#if defined(__gfx938__)

#define PAGED_MQA_TOPK_WAIT(OP)                \
    do {                                       \
        __builtin_amdgcn_sched_barrier(0);     \
        asm volatile(OP ::: "memory");         \
        __builtin_amdgcn_sched_barrier(0);     \
    } while (0)

__device__ __forceinline__ void topk_load_mls_tile(const uint8_t* src, uint8_t* dst, uint32_t filtered_rows = 0u) {
    matrix_load_128x16_b8_t(dst, make_mls_128x16_b8_srsrc(src, 128, filtered_rows));
}

__device__ __forceinline__ f8x16_t topk_read_mls_tile(uint8_t* data) {
    return __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(data));
}

// Monotonic float -> uint32_t bijection over valid scores (>= 1u; 0u reserved as invalid sentinel).
__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    if (!(x == x)) return 1u;
    if (x == 0.0f) return 0x80000000u;
    const uint32_t bits = __float_as_uint(x);
    const uint32_t u = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (u == 0u) ? 1u : u;
}

__device__ __forceinline__ int ffs_lane(uint64_t mask) {
    return __ffsll(static_cast<unsigned long long>(mask)) - 1;
}

__device__ __forceinline__ uint32_t popc_mask(uint64_t mask) {
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(mask)));
}

__device__ __forceinline__ uint32_t lane_rank_in_mask(uint64_t mask) {
    return __builtin_amdgcn_mbcnt_hi(
        static_cast<uint32_t>(mask >> 32),
        __builtin_amdgcn_mbcnt_lo(static_cast<uint32_t>(mask), 0u));
}

// Exact branchless floor(u / (2^d_shift - 1)) for u < 300M pages via single v_mul_hi_u32.
__device__ __forceinline__ uint32_t stage1_div_magic(int d_shift) {
    if (d_shift == 2) return 0x55555556u; // ceil(2^32 / 3)
    if (d_shift == 3) return 0x24924925u; // ceil(2^32 / 7)
    return 0x11111112u;                   // ceil(2^32 / 15)
}

__device__ __forceinline__ int stage1_skip_pages(int u, int d_shift, uint32_t magic) {
    return (d_shift == 1) ? u : static_cast<int>(__umulhi(static_cast<uint32_t>(u), magic));
}

struct RowPlan {
    int start;
    int end;
    int p_begin;
    int d_shift;
    int p_probe;
    int p_rem;
};

template <int Page, bool SingleQuery, typename ArgsT>
__device__ __forceinline__ RowPlan make_row_plan_ct(const ArgsT& a, int batch, int q_idx) {
    constexpr int kPageShift = (Page == 64) ? 6 : 5;
    const int row = SingleQuery ? batch : (batch * a.next_n + q_idx);
    const int end = SingleQuery
        ? ::max(0, a.context.template limit<1>(batch, 0, a.context.data[batch]))
        : ::max(0, a.context.limit(batch, q_idx, a.next_n));
    const int start = a.row_starts ? ::max(0, a.row_starts[row]) : 0;
    if (end - start <= a.topk) {
        return {start, end, 0, 0, 0, 0};
    }
    const int p_begin = start >> kPageShift;
    const int p_end = (end + Page - 1) >> kPageShift;
    const int p_tot = ::max(0, p_end - p_begin);
    const int d_shift = row_probe_shift(p_tot, a.topk, Page);
    const int p_probe = (p_tot + (1 << d_shift) - 1) >> d_shift;
    return {start, end, p_begin, d_shift, p_probe, p_tot - p_probe};
}

__device__ __forceinline__ RowPlan make_row_plan_rt(const PagedMqaTopkArgs& a, int batch, int q_idx) {
    const int row = (a.next_n == 1) ? batch : (batch * a.next_n + q_idx);
    const int end = ::max(0, a.context.limit(batch, q_idx, a.next_n));
    const int start = a.row_starts ? ::max(0, a.row_starts[row]) : 0;
    if (end - start <= a.topk) {
        return {start, end, 0, 0, 0, 0};
    }
    const int p_begin = start >> a.page_shift;
    const int p_end = (end + a.page_size - 1) >> a.page_shift;
    const int p_tot = ::max(0, p_end - p_begin);
    const int d_shift = row_probe_shift(p_tot, a.topk, a.page_size);
    const int p_probe = (p_tot + (1 << d_shift) - 1) >> d_shift;
    return {start, end, p_begin, d_shift, p_probe, p_tot - p_probe};
}

// 64-lane register-coalesced wave candidate buffer (0 B extra LDS, 2 VGPRs + 1 SGPR).
// Uses wave-private scratch LDS for O(1) constant-time compaction (zero serial while/shfl loops!).
struct WaveCandBuf {
    uint32_t u = 0u;
    int idx = 0;
    uint32_t cnt = 0u;

    __device__ __forceinline__ void flush(const PagedMqaTopkStage1Args& a, int row, int lane) {
        if (cnt == 0u) return;
        uint32_t* meta = a.row_meta + int64_t(row) * kTopkMetaStride;
        uint32_t base = 0u;
        if (lane == 0) base = atomicAdd(&meta[0], cnt);
        base = __builtin_amdgcn_readfirstlane(__shfl(base, 0, 64));
        if (base >= a.buf_cap) {
            if (lane == 0) meta[2] = 1u;
            cnt = 0u;
            return;
        }
        if (static_cast<uint32_t>(lane) < cnt) {
            const uint32_t slot = base + static_cast<uint32_t>(lane);
            if (slot < a.buf_cap) {
                a.cand_val[int64_t(row) * a.buf_cap + slot] = u;
                a.cand_idx[int64_t(row) * a.buf_cap + slot] = idx;
            } else {
                meta[2] = 1u;
            }
        }
        cnt = 0u;
    }

    __device__ __forceinline__ void push(
        const PagedMqaTopkStage1Args& a, int row, uint32_t tau,
        bool valid, float score, int token_idx, int lane, uint8_t* scratch) {
        const uint32_t val = valid ? float_to_ordered_u32(score) : 0u;
        const bool keep = valid && (val > tau);
        const uint64_t kmask = __ballot(keep);
        if (!kmask) return;
        const uint32_t add = popc_mask(kmask);
        if (cnt + add > 64u) {
            flush(a, row, lane);
        }
        uint32_t* lds_u = reinterpret_cast<uint32_t*>(scratch);
        int* lds_i = reinterpret_cast<int*>(scratch + 256);
        if (keep) {
            const uint32_t r = lane_rank_in_mask(kmask);
            lds_u[r] = val;
            lds_i[r] = token_idx;
        }
        PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
        const uint32_t ul = static_cast<uint32_t>(lane);
        if (ul >= cnt && ul < cnt + add) {
            u = lds_u[ul - cnt];
            idx = lds_i[ul - cnt];
        }
        PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
        cnt += add;
    }
};

// Direct unbuffered emitter for cold divergent / Rows=4 paths.
__device__ __forceinline__ void emit_stage1_direct(
    const PagedMqaTopkStage1Args& a, int row, uint32_t tau,
    bool valid, float score, int token_idx, int lane) {
    const uint32_t u = valid ? float_to_ordered_u32(score) : 0u;
    const bool keep = valid && (u > tau);
    const uint64_t kmask = __ballot(keep);
    if (!kmask) return;
    const uint32_t cnt = popc_mask(kmask);
    const int first = ffs_lane(kmask);
    uint32_t* meta = a.row_meta + int64_t(row) * kTopkMetaStride;
    uint32_t base = 0u;
    if (lane == first) base = atomicAdd(&meta[0], cnt);
    base = __builtin_amdgcn_readfirstlane(__shfl(base, first, 64));
    if (base >= a.buf_cap) {
        if (lane == first) meta[2] = 1u;
        return;
    }
    if (keep) {
        const uint32_t slot = base + lane_rank_in_mask(kmask);
        if (slot < a.buf_cap) {
            a.cand_val[int64_t(row) * a.buf_cap + slot] = u;
            a.cand_idx[int64_t(row) * a.buf_cap + slot] = token_idx;
        } else {
            meta[2] = 1u;
        }
    }
}

// 32-bit balanced page-tile distributor for next_n == 1 (groups of G rows, 4 pages per CTA tile).
template <int G, int Page, bool IsStage1, typename ArgsT>
class TopkGroupPageRange {
    const ArgsT& a_;
    int num_groups_;
    int group_, first_, end_group_, end_tile_;

    __device__ __forceinline__ unsigned group_tiles(int g) const {
        if (g >= num_groups_) return 0u;
        const int r0 = g * G;
        int max_pages = 0;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            const int r = r0 + i;
            if (r < a_.batch_size) {
                const RowPlan rp = make_row_plan_ct<Page, true>(a_, r, 0);
                const int np = IsStage1 ? rp.p_rem : rp.p_probe;
                if (np > max_pages) max_pages = np;
            }
        }
        return static_cast<unsigned>((max_pages + 3) >> 2);
    }

    __device__ __forceinline__ unsigned scan(unsigned value) const {
        const int lane = threadIdx.x & 63;
        #pragma unroll
        for (int offset = 1; offset < 64; offset <<= 1) {
            const unsigned left = __shfl_up(value, offset, 64);
            if (lane >= offset) value += left;
        }
        return value;
    }

    __device__ __forceinline__ void locate(unsigned prefix, unsigned previous,
                                           int base, unsigned target,
                                           int& grp, int& first) const {
        const int lane = threadIdx.x & 63;
        const auto mask = __ballot(base + lane < num_groups_ && prefix > target);
        if (mask && grp == num_groups_) {
            const int owner = __ffsll(mask) - 1;
            grp = base + owner;
            first = int(target - __shfl(previous, owner, 64));
        }
    }

public:
    __device__ __forceinline__ TopkGroupPageRange(const ArgsT& a)
        : a_(a), num_groups_((a.batch_size + G - 1) / G),
          group_(num_groups_), first_(0), end_group_(num_groups_), end_tile_(0) {
        const int lane = threadIdx.x & 63;
        const unsigned own = group_tiles(lane), first_prefix = scan(own);
        const unsigned first_sum = __shfl(first_prefix, 63, 64);
        unsigned total = first_sum;
        for (int base = 64; base < num_groups_; base += 64)
            total += __shfl(scan(group_tiles(base + lane)), 63, 64);
        total = __builtin_amdgcn_readfirstlane(total);
        if (total == 0u) return;

        const unsigned count = gridDim.x, id = blockIdx.x;
        const unsigned quotient = total / count;
        const unsigned remainder = total - quotient * count;
        const unsigned begin = id * quotient + (id < remainder ? id : remainder);
        const unsigned next_id = id + 1u;
        const unsigned end = next_id * quotient + (next_id < remainder ? next_id : remainder);
        if (begin >= end) return;

        locate(first_prefix, first_prefix - own, 0, begin, group_, first_);
        locate(first_prefix, first_prefix - own, 0, end, end_group_, end_tile_);
        unsigned offset = first_sum;
        for (int base = 64; base < num_groups_ && (group_ == num_groups_ || end_group_ == num_groups_); base += 64) {
            const unsigned own_b = group_tiles(base + lane), local = scan(own_b);
            const unsigned prefix = offset + local, previous = offset + (local - own_b);
            locate(prefix, previous, base, begin, group_, first_);
            locate(prefix, previous, base, end, end_group_, end_tile_);
            offset += __shfl(local, 63, 64);
        }
        group_ = __builtin_amdgcn_readfirstlane(group_);
        first_ = __builtin_amdgcn_readfirstlane(first_);
        end_group_ = __builtin_amdgcn_readfirstlane(end_group_);
        end_tile_ = __builtin_amdgcn_readfirstlane(end_tile_);
    }

    __device__ __forceinline__ bool next(int& grp, int& first, int& last) {
        while (group_ < num_groups_ && group_ <= end_group_) {
            grp = group_++;
            first = first_;
            first_ = 0;
            last = grp == end_group_ ? end_tile_ : int(group_tiles(grp));
            if (first < last) return true;
        }
        return false;
    }
};

// 32-bit balanced page-tile distributor for multi-query (next_n >= 2), 4 pages per CTA tile.
template <int Queries, int Page, bool IsStage1, typename ArgsT>
class TopkMultiQueryPageRange {
    const ArgsT& a_;
    int groups_per_req_, num_units_;
    int unit_, first_, end_unit_, end_tile_;

    __device__ __forceinline__ unsigned unit_tiles(int u) const {
        if (u >= num_units_) return 0u;
        const int req = (groups_per_req_ == 1) ? u : (u / groups_per_req_);
        const int q0 = (u - req * groups_per_req_) * Queries;
        int max_pages = 0;
        #pragma unroll
        for (int i = 0; i < Queries; ++i) {
            if (q0 + i < a_.next_n) {
                const RowPlan rp = make_row_plan_ct<Page, false>(a_, req, q0 + i);
                const int np = IsStage1 ? rp.p_rem : rp.p_probe;
                if (np > max_pages) max_pages = np;
            }
        }
        return static_cast<unsigned>((max_pages + 3) >> 2);
    }

    __device__ __forceinline__ unsigned scan(unsigned value) const {
        const int lane = threadIdx.x & 63;
        #pragma unroll
        for (int offset = 1; offset < 64; offset <<= 1) {
            const unsigned left = __shfl_up(value, offset, 64);
            if (lane >= offset) value += left;
        }
        return value;
    }

    __device__ __forceinline__ void locate(unsigned prefix, unsigned previous,
                                           int base, unsigned target,
                                           int& unit, int& first) const {
        const int lane = threadIdx.x & 63;
        const auto mask = __ballot(base + lane < num_units_ && prefix > target);
        if (mask && unit == num_units_) {
            const int owner = __ffsll(mask) - 1;
            unit = base + owner;
            first = int(target - __shfl(previous, owner, 64));
        }
    }

public:
    __device__ __forceinline__ TopkMultiQueryPageRange(const ArgsT& a)
        : a_(a),
          groups_per_req_((a.next_n + Queries - 1) / Queries),
          num_units_(a.batch_size * groups_per_req_),
          unit_(num_units_), first_(0), end_unit_(num_units_), end_tile_(0) {
        const int lane = threadIdx.x & 63;
        const unsigned own = unit_tiles(lane), first_prefix = scan(own);
        const unsigned first_sum = __shfl(first_prefix, 63, 64);
        unsigned total = first_sum;
        for (int base = 64; base < num_units_; base += 64)
            total += __shfl(scan(unit_tiles(base + lane)), 63, 64);
        total = __builtin_amdgcn_readfirstlane(total);
        if (total == 0u) return;

        const unsigned count = gridDim.x, id = blockIdx.x;
        const unsigned quotient = total / count;
        const unsigned remainder = total - quotient * count;
        const unsigned begin = id * quotient + (id < remainder ? id : remainder);
        const unsigned next_id = id + 1u;
        const unsigned end = next_id * quotient + (next_id < remainder ? next_id : remainder);
        if (begin >= end) return;

        locate(first_prefix, first_prefix - own, 0, begin, unit_, first_);
        locate(first_prefix, first_prefix - own, 0, end, end_unit_, end_tile_);
        unsigned offset = first_sum;
        for (int base = 64; base < num_units_ && (unit_ == num_units_ || end_unit_ == num_units_); base += 64) {
            const unsigned own_b = unit_tiles(base + lane), local = scan(own_b);
            const unsigned prefix = offset + local, previous = offset + (local - own_b);
            locate(prefix, previous, base, begin, unit_, first_);
            locate(prefix, previous, base, end, end_unit_, end_tile_);
            offset += __shfl(local, 63, 64);
        }
        unit_ = __builtin_amdgcn_readfirstlane(unit_);
        first_ = __builtin_amdgcn_readfirstlane(first_);
        end_unit_ = __builtin_amdgcn_readfirstlane(end_unit_);
        end_tile_ = __builtin_amdgcn_readfirstlane(end_tile_);
    }

    __device__ __forceinline__ int groups_per_req() const { return groups_per_req_; }

    __device__ __forceinline__ bool next(int& u, int& first, int& last) {
        while (unit_ < num_units_ && unit_ <= end_unit_) {
            u = unit_++;
            first = first_;
            first_ = 0;
            last = u == end_unit_ ? end_tile_ : int(unit_tiles(u));
            if (first < last) return true;
        }
        return false;
    }
};

// Compact non-unrolled cold fallback page scorer (keeps group/multiquery VGPRs <= 104 for 7 CTAs/CU).
template <int HeadTiles, int Page, int Tiles, bool IsStage1, typename ArgsT>
__device__ __forceinline__ void score_cold_page_nounroll(
    const ArgsT& a, int row, int idx_p, int lp, int pp,
    int rp_start, int rp_end, uint32_t tau,
    uint8_t* scratch, const f8x16_t (&q)[HeadTiles][2], const float (&weights)[HeadTiles],
    int lane, bool odd, bool hi2) {
    constexpr int kPageShift = (Page == 64) ? 6 : 5;
    if (pp < 0) {
        if constexpr (!IsStage1) {
            if (lane < Page) a.probe_val[int64_t(row) * a.buf_cap + idx_p * Page + lane] = 0u;
        }
        return;
    }
    const uint8_t* pd = a.kv + int64_t(pp) * a.kv_stride;
    const float* sf = reinterpret_cast<const float*>(pd + Page * 128);
    const bool active_out = (lane & 15) < 4;
    const int local_tok = ((lane >> 4) << 2) | (lane & 3);
    #pragma nounroll
    for (int st = 0; st < Tiles; ++st) {
        topk_load_mls_tile(pd + st * 16 * 128, scratch);
        PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
        f8x16_t k_frag[2];
        k_frag[0] = topk_read_mls_tile(scratch);
        k_frag[1] = topk_read_mls_tile(scratch + 1024);
        PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
        const float v = score_fp8_mls_single_scatter<HeadTiles, 0>(q, k_frag, weights, odd, hi2);
        const int tok = st * 16 + local_tok;
        const int n = (lp << kPageShift) + tok;
        const bool vld = active_out && (n >= rp_start) && (n < rp_end);
        if constexpr (!IsStage1) {
            if (active_out) {
                a.probe_val[int64_t(row) * a.buf_cap + idx_p * Page + tok] =
                    vld ? float_to_ordered_u32(v * sf[tok]) : 0u;
            }
        } else {
            emit_stage1_direct(a, row, tau, vld, v * sf[tok], n, lane);
        }
    }
}

// Unified single-row scorer for Stage 0A (coalesced w_res -> probe_val) and Stage 1 (WaveCandBuf -> cand).
template <int Heads, int Page, int Tiles, bool IsStage1, typename ArgsT>
__device__ __forceinline__ void score_single_row_8k(
    const ArgsT& a, int row, int first_blk, int last_blk) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int kPageShift = (Page == 64) ? 6 : 5;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;

    const RowPlan rp = make_row_plan_ct<Page, true>(a, row, 0);
    const int n_pages = __builtin_amdgcn_readfirstlane(IsStage1 ? rp.p_rem : rp.p_probe);
    if (n_pages <= 0) return;
    const int end_blk = __builtin_amdgcn_readfirstlane(::min(last_blk, (n_pages + 3) >> 2));
    if (first_blk >= end_blk) return;

    const int rp_start = __builtin_amdgcn_readfirstlane(rp.start);
    const int rp_end = __builtin_amdgcn_readfirstlane(rp.end);
    const int rp_pbegin = __builtin_amdgcn_readfirstlane(rp.p_begin);
    const int rp_dshift = __builtin_amdgcn_readfirstlane(rp.d_shift);
    const uint32_t rp_magic = IsStage1 ? __builtin_amdgcn_readfirstlane(stage1_div_magic(rp_dshift)) : 0u;

    uint32_t tau = 0u;
    if constexpr (IsStage1) {
        const uint32_t* meta = a.row_meta + int64_t(row) * kTopkMetaStride;
        if (__builtin_amdgcn_readfirstlane(meta[3]) != 0u) return;
        tau = __builtin_amdgcn_readfirstlane(meta[1]);
    }

    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[1][head_tiles][2];
    float weights[1][head_tiles];
    load_q_rows_8k_lds<Heads, 1>(a.q, a.weights, row, a.batch_size, lds, q, weights);

    const int* table = a.table + int64_t(row) * a.table_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);
    WaveCandBuf buf;

    for (int blk = first_blk; blk < end_blk; ++blk) {
        const int idx_p = (blk << 2) + wave;
        if (idx_p >= n_pages) continue;
        const int lp = IsStage1
            ? (rp_pbegin + idx_p + 1 + stage1_skip_pages(idx_p, rp_dshift, rp_magic))
            : (rp_pbegin + (idx_p << rp_dshift));
        const int pp = (lp < a.table_cols) ? __builtin_amdgcn_readfirstlane(table[lp]) : -1;
        if (pp < 0) {
            if constexpr (!IsStage1) {
                if (lane < Page) a.probe_val[int64_t(row) * a.buf_cap + idx_p * Page + lane] = 0u;
            }
            continue;
        }
        const uint8_t* page_data = a.kv + int64_t(pp) * a.kv_stride;
        const int pre_q4 = (lane >> 2) & 3;
        const int pre_tok = (pre_q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
        const int scale_idx = IsStage1 ? ((Tiles == 4) ? pre_tok : (pre_tok & (Page - 1))) : (lane & (Page - 1));
        const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
        topk_load_mls_tile(page_data, scratch);
        PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
        float raw = 0.f;
        paged_mqa_static_for<0, Tiles>([&](auto st_c) {
            constexpr int st = decltype(st_c)::value;
            f8x16_t k_frag[2];
            k_frag[0] = topk_read_mls_tile(scratch);
            k_frag[1] = topk_read_mls_tile(scratch + 1024);
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
            if constexpr (st + 1 < Tiles) {
                topk_load_mls_tile(page_data + (st + 1) * 16 * 128, scratch);
            }
            const float v = score_fp8_mls_single_scatter<head_tiles, st>(q[0], k_frag, weights[0], odd, hi2);
            if constexpr (st == 0) { raw = v; } else if (((lane >> 2) & 3) == st) { raw = v; }
            if constexpr (st + 1 < Tiles) {
                PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
            }
        });
        const int q4 = (lane >> 2) & 3;
        const bool lane_active = (Tiles == 4) || (q4 < Tiles);
        const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
        if constexpr (!IsStage1) {
            if (lane_active) w_res[tok_idx] = raw;
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
            if (lane < Page) {
                const int n_seq = (lp << kPageShift) + lane;
                const bool valid_seq = (n_seq >= rp_start) && (n_seq < rp_end);
                a.probe_val[int64_t(row) * a.buf_cap + idx_p * Page + lane] =
                    valid_seq ? float_to_ordered_u32(w_res[lane] * scale) : 0u;
            }
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
        } else {
            const int n = (lp << kPageShift) + tok_idx;
            const bool valid = lane_active && (n >= rp_start) && (n < rp_end);
            buf.push(a, row, tau, valid, raw * scale, n, lane, scratch);
        }
    }
    if constexpr (IsStage1) {
        buf.flush(a, row, lane);
    }
    __syncthreads();
}

// Unified shared-page G=3 scorer: keeps VGPRs <= 104 (7 CTAs/CU, 0 spills on gfx938) + 3-row WaveCandBuf!
template <int Heads, int Page, int Tiles, bool IsStage1, typename ArgsT>
__device__ __forceinline__ void score_shared_group3_8k(
    const ArgsT& a, int r0, int first_blk, int last_blk) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int kPageShift = (Page == 64) ? 6 : 5;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;

    int starts[3], ends[3], n_pages[3];
    uint32_t taus[3] = {0u, 0u, 0u};
    int max_pages = 0;
    int ref_pb = -1, ref_ds = -1;
    bool same_plan = true;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = r0 + i;
        if (r < a.batch_size) {
            const RowPlan rp = make_row_plan_ct<Page, true>(a, r, 0);
            starts[i] = __builtin_amdgcn_readfirstlane(rp.start);
            ends[i] = __builtin_amdgcn_readfirstlane(rp.end);
            n_pages[i] = __builtin_amdgcn_readfirstlane(IsStage1 ? rp.p_rem : rp.p_probe);
            if constexpr (IsStage1) {
                const uint32_t* meta = a.row_meta + int64_t(r) * kTopkMetaStride;
                if (__builtin_amdgcn_readfirstlane(meta[3]) != 0u) n_pages[i] = 0;
                else taus[i] = __builtin_amdgcn_readfirstlane(meta[1]);
            }
            if (n_pages[i] > 0) {
                if (n_pages[i] > max_pages) max_pages = n_pages[i];
                const int pb_i = __builtin_amdgcn_readfirstlane(rp.p_begin);
                const int ds_i = __builtin_amdgcn_readfirstlane(rp.d_shift);
                if (ref_pb < 0) { ref_pb = pb_i; ref_ds = ds_i; }
                else if (pb_i != ref_pb || ds_i != ref_ds) same_plan = false;
            }
        } else {
            starts[i] = 0; ends[i] = 0; n_pages[i] = 0;
        }
    }
    if (max_pages <= 0) return;
    const int end_blk = __builtin_amdgcn_readfirstlane(::min(last_blk, (max_pages + 3) >> 2));
    if (first_blk >= end_blk) return;

    if (!same_plan) {
        #pragma nounroll
        for (int i = 0; i < 3; ++i) {
            if (r0 + i < a.batch_size) {
                score_single_row_8k<Heads, Page, Tiles, IsStage1>(a, r0 + i, first_blk, end_blk);
            }
        }
        return;
    }

    const uint32_t ref_magic = IsStage1 ? __builtin_amdgcn_readfirstlane(stage1_div_magic(ref_ds)) : 0u;
    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[3][head_tiles][2];
    float weights[3][head_tiles];
    load_q_rows_8k_lds<Heads, 3>(a.q, a.weights, r0, a.batch_size, lds, q, weights);

    const int* t0 = a.table + int64_t(r0) * a.table_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);
    WaveCandBuf bufs[3];

    for (int blk = first_blk; blk < end_blk; ++blk) {
        const int idx_p = (blk << 2) + wave;
        if (idx_p >= max_pages) continue;
        const int lp = IsStage1
            ? (ref_pb + idx_p + 1 + stage1_skip_pages(idx_p, ref_ds, ref_magic))
            : (ref_pb + (idx_p << ref_ds));
        const bool in_tbl = lp < a.table_cols;
        const int p0 = (idx_p < n_pages[0] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[lp]) : -1;
        const int p1 = (idx_p < n_pages[1] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[a.table_stride + lp]) : -1;
        const int p2 = (idx_p < n_pages[2] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[2 * a.table_stride + lp]) : -1;
        const int sp = p0 >= 0 ? p0 : (p1 >= 0 ? p1 : p2);
        if (sp < 0) {
            if constexpr (!IsStage1) {
                if (lane < Page) {
                    if (idx_p < n_pages[0]) a.probe_val[int64_t(r0 + 0) * a.buf_cap + idx_p * Page + lane] = 0u;
                    if (idx_p < n_pages[1]) a.probe_val[int64_t(r0 + 1) * a.buf_cap + idx_p * Page + lane] = 0u;
                    if (idx_p < n_pages[2]) a.probe_val[int64_t(r0 + 2) * a.buf_cap + idx_p * Page + lane] = 0u;
                }
            }
            continue;
        }
        const bool all_same = (p0 < 0 || p0 == sp) && (p1 < 0 || p1 == sp) && (p2 < 0 || p2 == sp);

        if (all_same) {
            const uint8_t* page_data = a.kv + int64_t(sp) * a.kv_stride;
            const int pre_q4 = (lane >> 2) & 3;
            const int pre_tok = (pre_q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
            const int scale_idx = IsStage1 ? ((Tiles == 4) ? pre_tok : (pre_tok & (Page - 1))) : (lane & (Page - 1));
            const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
            topk_load_mls_tile(page_data, scratch);
            PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
            float res0 = 0.f, res1 = 0.f, res2 = 0.f;
            paged_mqa_static_for<0, Tiles>([&](auto st_c) {
                constexpr int st = decltype(st_c)::value;
                f8x16_t k_frag[2];
                k_frag[0] = topk_read_mls_tile(scratch);
                k_frag[1] = topk_read_mls_tile(scratch + 1024);
                PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
                if constexpr (st + 1 < Tiles) {
                    topk_load_mls_tile(page_data + (st + 1) * 16 * 128, scratch);
                }
                const bool mine = ((lane >> 2) & 3) == st;
                const float v0 = score_fp8_mls_single_scatter<head_tiles, st>(q[0], k_frag, weights[0], odd, hi2);
                if constexpr (st == 0) { res0 = v0; } else if (mine) { res0 = v0; }
                const float v1 = score_fp8_mls_single_scatter<head_tiles, st>(q[1], k_frag, weights[1], odd, hi2);
                if constexpr (st == 0) { res1 = v1; } else if (mine) { res1 = v1; }
                const float v2 = score_fp8_mls_single_scatter<head_tiles, st>(q[2], k_frag, weights[2], odd, hi2);
                if constexpr (st == 0) { res2 = v2; } else if (mine) { res2 = v2; }
                if constexpr (st + 1 < Tiles) {
                    PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
                }
            });
            const int q4 = (lane >> 2) & 3;
            const bool lane_active = (Tiles == 4) || (q4 < Tiles);
            const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
            if constexpr (!IsStage1) {
                if (lane_active) {
                    w_res[0 * Page + tok_idx] = res0;
                    w_res[1 * Page + tok_idx] = res1;
                    w_res[2 * Page + tok_idx] = res2;
                }
                PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
                if (lane < Page) {
                    const int n_seq = (lp << kPageShift) + lane;
                    const int slot = idx_p * Page + lane;
                    if (idx_p < n_pages[0]) {
                        const bool vld = (p0 >= 0) && (n_seq >= starts[0]) && (n_seq < ends[0]);
                        a.probe_val[int64_t(r0 + 0) * a.buf_cap + slot] = vld ? float_to_ordered_u32(w_res[0 * Page + lane] * scale) : 0u;
                    }
                    if (idx_p < n_pages[1]) {
                        const bool vld = (p1 >= 0) && (n_seq >= starts[1]) && (n_seq < ends[1]);
                        a.probe_val[int64_t(r0 + 1) * a.buf_cap + slot] = vld ? float_to_ordered_u32(w_res[1 * Page + lane] * scale) : 0u;
                    }
                    if (idx_p < n_pages[2]) {
                        const bool vld = (p2 >= 0) && (n_seq >= starts[2]) && (n_seq < ends[2]);
                        a.probe_val[int64_t(r0 + 2) * a.buf_cap + slot] = vld ? float_to_ordered_u32(w_res[2 * Page + lane] * scale) : 0u;
                    }
                }
                PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
            } else {
                const int n = (lp << kPageShift) + tok_idx;
                if (p0 >= 0) {
                    bufs[0].push(a, r0 + 0, taus[0], lane_active && n >= starts[0] && n < ends[0], res0 * scale, n, lane, scratch);
                }
                if (p1 >= 0) {
                    bufs[1].push(a, r0 + 1, taus[1], lane_active && n >= starts[1] && n < ends[1], res1 * scale, n, lane, scratch);
                }
                if (p2 >= 0) {
                    bufs[2].push(a, r0 + 2, taus[2], lane_active && n >= starts[2] && n < ends[2], res2 * scale, n, lane, scratch);
                }
            }
        } else {
            const int pps[3] = {p0, p1, p2};
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                if (idx_p < n_pages[i]) {
                    score_cold_page_nounroll<head_tiles, Page, Tiles, IsStage1>(
                        a, r0 + i, idx_p, lp, pps[i], starts[i], ends[i], taus[i],
                        scratch, q[i], weights[i], lane, odd, hi2);
                }
            }
        }
    }
    if constexpr (IsStage1) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            if (r0 + i < a.batch_size) bufs[i].flush(a, r0 + i, lane);
        }
    }
    __syncthreads();
}

// Unified native multi-query (next_n >= 2) scorer for Stage 0A and Stage 1.
template <int Heads, int Page, int Tiles, int Rows, bool IsStage1, typename ArgsT>
__device__ __forceinline__ void score_multiquery_8k(
    const ArgsT& a, int req, int q0, int first_blk, int last_blk) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int kPageShift = (Page == 64) ? 6 : 5;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;

    const int r0 = req * a.next_n + q0;
    int starts[Rows], ends[Rows], n_pages[Rows];
    uint32_t taus[Rows];
    int max_pages = 0;
    int ref_pb = -1, ref_ds = -1;
    bool same_plan = true;
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        taus[i] = 0u;
        if (q0 + i < a.next_n) {
            const RowPlan rp = make_row_plan_ct<Page, false>(a, req, q0 + i);
            starts[i] = __builtin_amdgcn_readfirstlane(rp.start);
            ends[i] = __builtin_amdgcn_readfirstlane(rp.end);
            n_pages[i] = __builtin_amdgcn_readfirstlane(IsStage1 ? rp.p_rem : rp.p_probe);
            if constexpr (IsStage1) {
                const uint32_t* meta = a.row_meta + int64_t(r0 + i) * kTopkMetaStride;
                if (__builtin_amdgcn_readfirstlane(meta[3]) != 0u) n_pages[i] = 0;
                else taus[i] = __builtin_amdgcn_readfirstlane(meta[1]);
            }
            if (n_pages[i] > 0) {
                if (n_pages[i] > max_pages) max_pages = n_pages[i];
                const int pb_i = __builtin_amdgcn_readfirstlane(rp.p_begin);
                const int ds_i = __builtin_amdgcn_readfirstlane(rp.d_shift);
                if (ref_pb < 0) { ref_pb = pb_i; ref_ds = ds_i; }
                else if (pb_i != ref_pb || ds_i != ref_ds) same_plan = false;
            }
        } else {
            starts[i] = 0; ends[i] = 0; n_pages[i] = 0;
        }
    }
    if (max_pages <= 0) return;
    const int end_blk = __builtin_amdgcn_readfirstlane(::min(last_blk, (max_pages + 3) >> 2));
    if (first_blk >= end_blk) return;

    if constexpr (Rows > 1) {
        if (!same_plan) {
            #pragma nounroll
            for (int i = 0; i < Rows; ++i) {
                if (q0 + i < a.next_n) {
                    score_multiquery_8k<Heads, Page, Tiles, 1, IsStage1>(a, req, q0 + i, first_blk, end_blk);
                }
            }
            return;
        }
    }

    const uint32_t ref_magic = IsStage1 ? __builtin_amdgcn_readfirstlane(stage1_div_magic(ref_ds)) : 0u;
    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[Rows][head_tiles][2];
    float weights[Rows][head_tiles];
    load_q_rows_8k_lds<Heads, Rows>(a.q, a.weights, r0, a.batch_size * a.next_n, lds, q, weights);

    const int* table = a.table + int64_t(req) * a.table_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);

    WaveCandBuf bufs[Rows <= 2 ? Rows : 1];
    for (int blk = first_blk; blk < end_blk; ++blk) {
        const int idx_p = (blk << 2) + wave;
        if (idx_p >= max_pages) continue;
        const int lp = IsStage1
            ? (ref_pb + idx_p + 1 + stage1_skip_pages(idx_p, ref_ds, ref_magic))
            : (ref_pb + (idx_p << ref_ds));
        const int pp = (lp < a.table_cols) ? __builtin_amdgcn_readfirstlane(table[lp]) : -1;
        if (pp < 0) {
            if constexpr (!IsStage1) {
                if (lane < Page) {
                    #pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        if (idx_p < n_pages[i]) {
                            a.probe_val[int64_t(r0 + i) * a.buf_cap + idx_p * Page + lane] = 0u;
                        }
                    }
                }
            }
            continue;
        }
        const uint8_t* page_data = a.kv + int64_t(pp) * a.kv_stride;
        const int pre_q4 = (lane >> 2) & 3;
        const int pre_tok = (pre_q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
        const int scale_idx = IsStage1 ? ((Tiles == 4) ? pre_tok : (pre_tok & (Page - 1))) : (lane & (Page - 1));
        const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
        topk_load_mls_tile(page_data, scratch);
        PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
        float res[Rows];
        paged_mqa_static_for<0, Tiles>([&](auto st_c) {
            constexpr int st = decltype(st_c)::value;
            f8x16_t k_frag[2];
            k_frag[0] = topk_read_mls_tile(scratch);
            k_frag[1] = topk_read_mls_tile(scratch + 1024);
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
            if constexpr (st + 1 < Tiles) {
                topk_load_mls_tile(page_data + (st + 1) * 16 * 128, scratch);
            }
            const bool mine = ((lane >> 2) & 3) == st;
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                const float v = score_fp8_mls_single_scatter<head_tiles, st>(q[i], k_frag, weights[i], odd, hi2);
                if constexpr (st == 0) { res[i] = v; } else if (mine) { res[i] = v; }
            }
            if constexpr (st + 1 < Tiles) {
                PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
            }
        });
        const int q4 = (lane >> 2) & 3;
        const bool lane_active = (Tiles == 4) || (q4 < Tiles);
        const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
        if constexpr (!IsStage1) {
            if (lane_active) {
                #pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    w_res[i * Page + tok_idx] = res[i];
                }
            }
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
            if (lane < Page) {
                const int n_seq = (lp << kPageShift) + lane;
                const int slot = idx_p * Page + lane;
                #pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    if (idx_p < n_pages[i]) {
                        const bool vld = (n_seq >= starts[i]) && (n_seq < ends[i]);
                        a.probe_val[int64_t(r0 + i) * a.buf_cap + slot] =
                            vld ? float_to_ordered_u32(w_res[i * Page + lane] * scale) : 0u;
                    }
                }
            }
            PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
        } else {
            const int n = (lp << kPageShift) + tok_idx;
            #pragma unroll
            for (int i = 0; i < Rows; ++i) {
                if (idx_p < n_pages[i]) {
                    const bool vld = lane_active && (n >= starts[i]) && (n < ends[i]);
                    if constexpr (Rows <= 2) {
                        bufs[i].push(a, r0 + i, taus[i], vld, res[i] * scale, n, lane, scratch);
                    } else {
                        emit_stage1_direct(a, r0 + i, taus[i], vld, res[i] * scale, n, lane);
                    }
                }
            }
        }
    }
    if constexpr (IsStage1 && Rows <= 2) {
        #pragma unroll
        for (int i = 0; i < Rows; ++i) bufs[i].flush(a, r0 + i, lane);
    }
    __syncthreads();
}

// ============================================================================
// 1024-Thread (16-Wave, 32 KiB LDS -> 2 CTAs/CU = 100% CU Occupancy)
// 11-Bit Bank-Spread + In-LDS Compacting 2-Pass Radix Select
// ============================================================================
// Single-atomic-per-uint4 wave-batched emit: collapses 4 per-element ds_add_rtn into 1!
// Handles partial active waves safely (finds highest active lane via __ballot(true) instead of lane 63).
template <typename EmitFn>
__device__ __forceinline__ void emit_uint4_wave(
    uint4 v4, uint32_t base_idx,
    bool k0, bool k1, bool k2, bool k3,
    uint32_t* sh_pos, int lane, EmitFn&& emit_fn) {
    const uint32_t my_cnt = static_cast<uint32_t>(k0) + static_cast<uint32_t>(k1) +
                            static_cast<uint32_t>(k2) + static_cast<uint32_t>(k3);
    if (!__ballot(my_cnt != 0u)) return;
    const uint64_t active_lanes = __ballot(true);
    const int last_lane = 63 - __clzll(static_cast<unsigned long long>(active_lanes));
    uint32_t ps = my_cnt;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const uint32_t left = __shfl_up(ps, off, 64);
        if (lane >= off) ps += left;
    }
    uint32_t wbase = 0u;
    if (lane == last_lane) {
        if (ps > 0u) wbase = atomicAdd(sh_pos, ps);
    }
    wbase = __shfl(wbase, last_lane, 64);
    if (my_cnt > 0u) {
        uint32_t p = wbase + (ps - my_cnt);
        if (k0) emit_fn(v4.x, base_idx + 0u, p++);
        if (k1) emit_fn(v4.y, base_idx + 1u, p++);
        if (k2) emit_fn(v4.z, base_idx + 2u, p++);
        if (k3) emit_fn(v4.w, base_idx + 3u, p++);
    }
}

template <typename EmitFn>
__device__ __forceinline__ void emit_scalar_wave(
    bool keep, uint32_t u, uint32_t idx, uint32_t* sh_pos, int lane, EmitFn&& emit_fn) {
    const uint64_t km = __ballot(keep);
    if (!km) return;
    const int first = ffs_lane(km);
    uint32_t base = 0u;
    if (lane == first) base = atomicAdd(sh_pos, popc_mask(km));
    base = __shfl(base, first, 64);
    if (keep) emit_fn(u, idx, base + lane_rank_in_mask(km));
}

// Fast 128-bin descending threshold finder (1 wave, 2 iterations = ~0.1 us).
__device__ __forceinline__ void find_bin_128(
    const uint32_t* __restrict__ hist, uint32_t target,
    uint32_t* __restrict__ sh_out, int tid) {
    if (tid < 64) {
        const int lane = tid;
        if (lane == 0) { sh_out[0] = 0u; sh_out[1] = 0u; sh_out[2] = 0u; }
        uint32_t running = 0u;
        bool done = false;
        #pragma unroll
        for (int base = 127; base >= 0; base -= 64) {
            const uint32_t own = hist[base - lane];
            uint32_t ps = own;
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) {
                const uint32_t left = __shfl_up(ps, off, 64);
                if (lane >= off) ps += left;
            }
            const uint32_t total = running + ps;
            const uint64_t hit = __ballot(total >= target);
            if (hit && !done) {
                const int w = ffs_lane(hit);
                const uint32_t incl = __shfl(total, w, 64);
                const uint32_t w_own = __shfl(own, w, 64);
                if (lane == 0) {
                    sh_out[0] = static_cast<uint32_t>(base - w);
                    sh_out[1] = incl - w_own;
                    sh_out[2] = w_own;
                }
                done = true;
            }
            running = __shfl(total, 63, 64);
        }
    }
    __syncthreads();
}

// Parallel 16-wave reduction over 2048 descending bins (128 bins/wave = ~0.25 us).
__device__ __forceinline__ void find_bin_2048(
    const uint32_t* __restrict__ hist, uint32_t target,
    uint32_t* __restrict__ sh_slice, uint32_t* __restrict__ sh_out,
    int tid, int lane, int wave) {
    const int base_hi = 2047 - (wave << 7);
    uint32_t s = hist[base_hi - lane] + hist[base_hi - 64 - lane];
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) s += __shfl_xor(s, off, 64);
    if (lane == 0) sh_slice[wave] = s;
    __syncthreads();

    if (tid < 64) {
        const uint32_t sv = (lane < 16) ? sh_slice[lane] : 0u;
        uint32_t ps = sv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t left = __shfl_up(ps, off, 64);
            if (lane >= off) ps += left;
        }
        const uint64_t hit = __ballot((lane < 16) && (ps >= target));
        if (!hit) {
            if (lane == 0) { sh_out[0] = 0u; sh_out[1] = 0u; sh_out[2] = 0u; }
        } else {
            const int win_s = ffs_lane(hit);
            const uint32_t before_s = __shfl(ps - sv, win_s, 64);
            const int slice_hi = 2047 - (win_s << 7);
            uint32_t running = before_s;
            bool done = false;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int b_hi = slice_hi - (sub << 6);
                const uint32_t own = hist[b_hi - lane];
                uint32_t p = own;
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    const uint32_t left = __shfl_up(p, off, 64);
                    if (lane >= off) p += left;
                }
                const uint32_t total = running + p;
                const uint64_t bh = __ballot(total >= target);
                if (bh && !done) {
                    const int w = ffs_lane(bh);
                    const uint32_t incl = __shfl(total, w, 64);
                    const uint32_t w_own = __shfl(own, w, 64);
                    if (lane == 0) {
                        sh_out[0] = static_cast<uint32_t>(b_hi - w);
                        sh_out[1] = incl - w_own;
                        sh_out[2] = w_own;
                    }
                    done = true;
                }
                running = __shfl(total, 63, 64);
            }
        }
    }
    __syncthreads();
}

// Parallel 16-wave reduction over 1024 descending bins (64 bins/wave = ~0.2 us).
__device__ __forceinline__ void find_bin_1024(
    const uint32_t* __restrict__ hist, uint32_t target,
    uint32_t* __restrict__ sh_slice, uint32_t* __restrict__ sh_out,
    int tid, int lane, int wave) {
    const int base_hi = 1023 - (wave << 6);
    uint32_t s = hist[base_hi - lane];
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) s += __shfl_xor(s, off, 64);
    if (lane == 0) sh_slice[wave] = s;
    __syncthreads();

    if (tid < 64) {
        const uint32_t sv = (lane < 16) ? sh_slice[lane] : 0u;
        uint32_t ps = sv;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const uint32_t left = __shfl_up(ps, off, 64);
            if (lane >= off) ps += left;
        }
        const uint64_t hit = __ballot((lane < 16) && (ps >= target));
        if (!hit) {
            if (lane == 0) { sh_out[0] = 0u; sh_out[1] = 0u; sh_out[2] = 0u; }
        } else {
            const int win_s = ffs_lane(hit);
            const uint32_t before_s = __shfl(ps - sv, win_s, 64);
            const int b_hi = 1023 - (win_s << 6);
            const uint32_t own = hist[b_hi - lane];
            uint32_t p = own;
            #pragma unroll
            for (int off = 1; off < 64; off <<= 1) {
                const uint32_t left = __shfl_up(p, off, 64);
                if (lane >= off) p += left;
            }
            const uint32_t total = before_s + p;
            const uint64_t bh = __ballot(total >= target);
            if (bh) {
                const int w = ffs_lane(bh);
                const uint32_t incl = __shfl(total, w, 64);
                const uint32_t w_own = __shfl(own, w, 64);
                if (lane == 0) {
                    sh_out[0] = static_cast<uint32_t>(b_hi - w);
                    sh_out[1] = incl - w_own;
                    sh_out[2] = w_own;
                }
            }
        }
    }
    __syncthreads();
}

// Resolve bottom NumBits (21 or 10) inside LDS over compacted tie_u[0..tn-1] (<= 3968) using 7-bit passes.
template <int StartShift, typename EmitFn>
__device__ __forceinline__ uint32_t resolve_ties_in_lds(
    const uint32_t* __restrict__ tie_u, const uint32_t* __restrict__ tie_idx, uint32_t tn,
    uint32_t rem, uint32_t prefix_hi, uint32_t base_emitted,
    uint32_t* __restrict__ sh_h128, uint32_t* __restrict__ sh_ctrl,
    int tid, int lane, EmitFn&& emit_fn) {
    uint32_t cur_prefix = prefix_hi;
    uint32_t cur_rem = rem;
    uint32_t acc_gt = base_emitted;
    int shift = StartShift;
    bool exact_all = false;

    #pragma unroll
    for (int step = 0; step < (StartShift / 7); ++step) {
        shift -= 7;
        const uint32_t p_shift = static_cast<uint32_t>(shift + 7);
        if (tid < 128) sh_h128[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
            const uint32_t v = tie_u[i];
            if ((v >> p_shift) == cur_prefix) {
                atomicAdd(&sh_h128[(v >> shift) & 127u], 1u);
            }
        }
        __syncthreads();
        find_bin_128(sh_h128, cur_rem, sh_ctrl, tid);
        const uint32_t b = sh_ctrl[0], gt = sh_ctrl[1], cnt = sh_ctrl[2];
        cur_prefix = (cur_prefix << 7) | b;
        acc_gt += gt;
        if (gt + cnt == cur_rem) {
            exact_all = true;
            break;
        }
        cur_rem -= gt;
    }

    const uint32_t u_star = cur_prefix << shift;
    if (tid == 0) sh_ctrl[5] = acc_gt;
    __syncthreads();

    for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
        const uint32_t v = tie_u[i];
        const uint32_t ix = tie_idx[i];
        if (exact_all) {
            emit_scalar_wave(v >= u_star, v, ix, &sh_ctrl[4], lane, emit_fn);
        } else {
            emit_scalar_wave(v > u_star, v, ix, &sh_ctrl[4], lane, emit_fn);
            emit_scalar_wave(v == u_star, v, ix, &sh_ctrl[5], lane, emit_fn);
        }
    }
    return u_star;
}

// 1024-thread exact Top-K Radix Select using ONLY 32,768 B LDS (2 CTAs/CU = 100% CU occupancy!).
// Common path (cnt0 <= 3968): ONLY 2 full scans of vals[0..N-1], 1 atomic per uint4, 0 bank conflicts.
template <typename EmitFn>
__device__ __forceinline__ uint32_t radix_select_emit_1024(
    const uint32_t* __restrict__ vals, uint32_t N, uint32_t K,
    uint32_t* __restrict__ smem_u32,
    int tid, int lane, int wave, EmitFn&& emit_fn) {
    constexpr uint32_t kMaxTie = 3968u;
    uint32_t* sh_ctrl = smem_u32 + 7936;   // [0..7]
    uint32_t* sh_h128 = smem_u32 + 7944;   // [0..127] (also used as sh_slice[0..15])
    const uint32_t n4 = N & ~3u;
    constexpr uint32_t stride4 = 1024u * 4u;

    // Pass 1: 11-bit (u >> 21), 2048 bins x 4-way bank-spread = 8192 dwords (32 KiB LDS)
    // + register counter for exact 0.0f (0x80000000u -> bin 1024) to skip ReLU-zero atomics.
    #pragma unroll
    for (int k = 0; k < 8; ++k) smem_u32[tid + k * 1024] = 0u;
    __syncthreads();

    const uint32_t bank4 = static_cast<uint32_t>(lane & 3);
    uint32_t zcnt = 0u;
    auto acc_p1 = [&](uint32_t v) {
        if (v == 0u) return;
        if (v == 0x80000000u) ++zcnt;
        else atomicAdd(&smem_u32[((v >> 21) << 2) | bank4], 1u);
    };
    for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
        acc_p1(v4.x); acc_p1(v4.y); acc_p1(v4.z); acc_p1(v4.w);
    }
    for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
        acc_p1(vals[i]);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) zcnt += __shfl_xor(zcnt, off, 64);
    if (lane == 0 && zcnt > 0u) atomicAdd(&smem_u32[(1024u << 2) | (wave & 3)], zcnt);
    __syncthreads();

    // In-place 4->1 reduction of 2048 bins into smem_u32[0..2047] (frees smem_u32[2048..8191]).
    const uint32_t p0 = static_cast<uint32_t>(tid) << 2;
    const uint32_t p1 = static_cast<uint32_t>(tid + 1024) << 2;
    const uint32_t sum0 = smem_u32[p0] + smem_u32[p0 + 1] + smem_u32[p0 + 2] + smem_u32[p0 + 3];
    const uint32_t sum1 = smem_u32[p1] + smem_u32[p1 + 1] + smem_u32[p1 + 2] + smem_u32[p1 + 3];
    __syncthreads();
    smem_u32[tid] = sum0;
    smem_u32[tid + 1024] = sum1;
    __syncthreads();

    find_bin_2048(smem_u32, K, sh_h128, sh_ctrl, tid, lane, wave);
    const uint32_t b0 = sh_ctrl[0], gt0 = sh_ctrl[1], cnt0 = sh_ctrl[2];

    // Fast exit 1: exact boundary on 11-bit Pass 1 (2 full scans total).
    if (gt0 + cnt0 == K) {
        if (tid == 0) sh_ctrl[4] = 0u;
        __syncthreads();
        uint32_t lmin = 0xffffffffu;
        for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
            const bool k0 = v4.x != 0u && (v4.x >> 21) >= b0; if (k0) lmin = ::min(lmin, v4.x);
            const bool k1 = v4.y != 0u && (v4.y >> 21) >= b0; if (k1) lmin = ::min(lmin, v4.y);
            const bool k2 = v4.z != 0u && (v4.z >> 21) >= b0; if (k2) lmin = ::min(lmin, v4.z);
            const bool k3 = v4.w != 0u && (v4.w >> 21) >= b0; if (k3) lmin = ::min(lmin, v4.w);
            emit_uint4_wave(v4, i, k0, k1, k2, k3, &sh_ctrl[4], lane, emit_fn);
        }
        for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
            const uint32_t v = vals[i];
            const bool kp = v != 0u && (v >> 21) >= b0;
            if (kp) lmin = ::min(lmin, v);
            emit_scalar_wave(kp, v, i, &sh_ctrl[4], lane, emit_fn);
        }
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) lmin = ::min(lmin, __shfl_xor(lmin, off, 64));
        if (lane == 0) sh_h128[wave] = lmin;
        __syncthreads();
        if (tid == 0) {
            uint32_t gmin = 0xffffffffu;
            for (int w = 0; w < 16; ++w) gmin = ::min(gmin, sh_h128[w]);
            sh_ctrl[6] = (gmin == 0xffffffffu) ? (b0 << 21) : gmin;
        }
        __syncthreads();
        return sh_ctrl[6];
    }

    const uint32_t rem1 = K - gt0;

    // Pass 2A (FAST 2-PASS PATH — hits on ~95%+ of 16K..64K rows!):
    // Fuses emit of (v >> 21) > b0 + in-LDS compaction of (v >> 21) == b0 (<= 3968) -> 0 more global reads!
    if (cnt0 <= kMaxTie) {
        uint32_t* tie_u = smem_u32;
        uint32_t* tie_idx = smem_u32 + kMaxTie;
        if (tid == 0) { sh_ctrl[4] = 0u; sh_ctrl[5] = 0u; }
        __syncthreads();

        auto push_tie_fn = [&](uint32_t u, uint32_t idx, uint32_t p) {
            if (p < kMaxTie) {
                tie_u[p] = u;
                tie_idx[p] = idx;
            }
        };

        for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
            const uint32_t h0 = v4.x >> 21, h1 = v4.y >> 21, h2 = v4.z >> 21, h3 = v4.w >> 21;
            emit_uint4_wave(v4, i,
                            v4.x != 0u && h0 > b0, v4.y != 0u && h1 > b0,
                            v4.z != 0u && h2 > b0, v4.w != 0u && h3 > b0,
                            &sh_ctrl[4], lane, emit_fn);
            emit_uint4_wave(v4, i,
                            v4.x != 0u && h0 == b0, v4.y != 0u && h1 == b0,
                            v4.z != 0u && h2 == b0, v4.w != 0u && h3 == b0,
                            &sh_ctrl[5], lane, push_tie_fn);
        }
        for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
            const uint32_t v = vals[i];
            const uint32_t h = v >> 21;
            emit_scalar_wave(v != 0u && h > b0, v, i, &sh_ctrl[4], lane, emit_fn);
            emit_scalar_wave(v != 0u && h == b0, v, i, &sh_ctrl[5], lane, push_tie_fn);
        }
        __syncthreads();

        const uint32_t tn = ::min(sh_ctrl[5], kMaxTie);
        return resolve_ties_in_lds<21>(tie_u, tie_idx, tn, rem1, b0, gt0, sh_h128, sh_ctrl, tid, lane, emit_fn);
    }

    // Pass 2B (cnt0 > 3968): fused emit of (v >> 21) > b0 + 11-bit (v >> 10) & 2047 hist of == b0.
    smem_u32[tid] = 0u;
    smem_u32[tid + 1024] = 0u;
    if (tid == 0) sh_ctrl[4] = 0u;
    __syncthreads();

    uint32_t z11 = 0u;
    auto acc_p2 = [&](uint32_t v) {
        if (v != 0u && (v >> 21) == b0) {
            const uint32_t b1 = (v >> 10) & 2047u;
            if (b1 == 0u) ++z11;
            else atomicAdd(&smem_u32[b1], 1u);
        }
    };
    for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
        emit_uint4_wave(v4, i,
                        v4.x != 0u && (v4.x >> 21) > b0, v4.y != 0u && (v4.y >> 21) > b0,
                        v4.z != 0u && (v4.z >> 21) > b0, v4.w != 0u && (v4.w >> 21) > b0,
                        &sh_ctrl[4], lane, emit_fn);
        acc_p2(v4.x); acc_p2(v4.y); acc_p2(v4.z); acc_p2(v4.w);
    }
    for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
        const uint32_t v = vals[i];
        emit_scalar_wave(v != 0u && (v >> 21) > b0, v, i, &sh_ctrl[4], lane, emit_fn);
        acc_p2(v);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) z11 += __shfl_xor(z11, off, 64);
    if (lane == 0 && z11 > 0u) atomicAdd(&smem_u32[0], z11);
    __syncthreads();

    find_bin_2048(smem_u32, rem1, sh_h128, sh_ctrl, tid, lane, wave);
    const uint32_t b1 = sh_ctrl[0], gt1 = sh_ctrl[1], cnt1 = sh_ctrl[2];
    const uint32_t prefix22 = (b0 << 11) | b1;

    if (gt1 + cnt1 == rem1) {
        for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
            emit_uint4_wave(v4, i,
                            v4.x != 0u && (v4.x >> 21) == b0 && (v4.x >> 10) >= prefix22,
                            v4.y != 0u && (v4.y >> 21) == b0 && (v4.y >> 10) >= prefix22,
                            v4.z != 0u && (v4.z >> 21) == b0 && (v4.z >> 10) >= prefix22,
                            v4.w != 0u && (v4.w >> 21) == b0 && (v4.w >> 10) >= prefix22,
                            &sh_ctrl[4], lane, emit_fn);
        }
        for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
            const uint32_t v = vals[i];
            emit_scalar_wave(v != 0u && (v >> 21) == b0 && (v >> 10) >= prefix22, v, i, &sh_ctrl[4], lane, emit_fn);
        }
        return prefix22 << 10;
    }

    const uint32_t rem2 = rem1 - gt1;

    // Pass 3A (cnt1 <= 3968): fuse emit of (==b0, >prefix22) + LDS compact ==prefix22 -> in-LDS 10-bit resolve!
    if (cnt1 <= kMaxTie) {
        uint32_t* tie_u = smem_u32;
        uint32_t* tie_idx = smem_u32 + kMaxTie;
        if (tid == 0) sh_ctrl[5] = 0u;
        __syncthreads();

        auto push_tie_fn = [&](uint32_t u, uint32_t idx, uint32_t p) {
            if (p < kMaxTie) { tie_u[p] = u; tie_idx[p] = idx; }
        };

        for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
            emit_uint4_wave(v4, i,
                            v4.x != 0u && (v4.x >> 21) == b0 && (v4.x >> 10) > prefix22,
                            v4.y != 0u && (v4.y >> 21) == b0 && (v4.y >> 10) > prefix22,
                            v4.z != 0u && (v4.z >> 21) == b0 && (v4.z >> 10) > prefix22,
                            v4.w != 0u && (v4.w >> 21) == b0 && (v4.w >> 10) > prefix22,
                            &sh_ctrl[4], lane, emit_fn);
            emit_uint4_wave(v4, i,
                            v4.x != 0u && (v4.x >> 10) == prefix22,
                            v4.y != 0u && (v4.y >> 10) == prefix22,
                            v4.z != 0u && (v4.z >> 10) == prefix22,
                            v4.w != 0u && (v4.w >> 10) == prefix22,
                            &sh_ctrl[5], lane, push_tie_fn);
        }
        for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
            const uint32_t v = vals[i];
            emit_scalar_wave(v != 0u && (v >> 21) == b0 && (v >> 10) > prefix22, v, i, &sh_ctrl[4], lane, emit_fn);
            emit_scalar_wave(v != 0u && (v >> 10) == prefix22, v, i, &sh_ctrl[5], lane, push_tie_fn);
        }
        __syncthreads();

        const uint32_t tn = ::min(sh_ctrl[5], kMaxTie);
        // Bottom 10 bits resolved inside LDS via 1024-bin? No, sh_h128 is 128 bins: 5+5 bits (32+32 bins)!
        if (tid < 32) sh_h128[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
            atomicAdd(&sh_h128[(tie_u[i] >> 5) & 31u], 1u);
        }
        __syncthreads();
        if (tid < 64) {
            const uint32_t own = (lane < 32) ? sh_h128[31 - lane] : 0u;
            uint32_t ps = own;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t left = __shfl_up(ps, off, 64);
                if (lane >= off) ps += left;
            }
            const uint64_t hit = __ballot((lane < 32) && (ps >= rem2));
            if (hit) {
                const int w = ffs_lane(hit);
                const uint32_t incl = __shfl(ps, w, 64);
                const uint32_t w_own = __shfl(own, w, 64);
                if (lane == 0) { sh_ctrl[0] = static_cast<uint32_t>(31 - w); sh_ctrl[1] = incl - w_own; sh_ctrl[2] = w_own; }
            } else if (lane == 0) { sh_ctrl[0] = 0u; sh_ctrl[1] = 0u; sh_ctrl[2] = 0u; }
        }
        __syncthreads();
        const uint32_t b2a = sh_ctrl[0], gt2a = sh_ctrl[1], cnt2a = sh_ctrl[2];
        uint32_t u_star = (prefix22 << 10) | (b2a << 5);
        uint32_t total_gt = gt0 + gt1 + gt2a;
        bool exact_low = (gt2a + cnt2a == rem2);
        if (!exact_low) {
            const uint32_t rem2b = rem2 - gt2a;
            if (tid < 32) sh_h128[tid] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
                const uint32_t v = tie_u[i];
                if (((v >> 5) & 31u) == b2a) atomicAdd(&sh_h128[v & 31u], 1u);
            }
            __syncthreads();
            if (tid < 64) {
                const uint32_t own = (lane < 32) ? sh_h128[31 - lane] : 0u;
                uint32_t ps = own;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t left = __shfl_up(ps, off, 64);
                    if (lane >= off) ps += left;
                }
                const uint64_t hit = __ballot((lane < 32) && (ps >= rem2b));
                if (hit) {
                    const int w = ffs_lane(hit);
                    const uint32_t incl = __shfl(ps, w, 64);
                    const uint32_t w_own = __shfl(own, w, 64);
                    if (lane == 0) { sh_ctrl[0] = static_cast<uint32_t>(31 - w); sh_ctrl[1] = incl - w_own; }
                } else if (lane == 0) { sh_ctrl[0] = 0u; sh_ctrl[1] = 0u; }
            }
            __syncthreads();
            u_star = (prefix22 << 10) | (b2a << 5) | sh_ctrl[0];
            total_gt = gt0 + gt1 + gt2a + sh_ctrl[1];
        }
        if (tid == 0) sh_ctrl[5] = total_gt;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
            const uint32_t v = tie_u[i];
            const uint32_t ix = tie_idx[i];
            if (exact_low) {
                emit_scalar_wave(v >= u_star, v, ix, &sh_ctrl[4], lane, emit_fn);
            } else {
                emit_scalar_wave(v > u_star, v, ix, &sh_ctrl[4], lane, emit_fn);
                emit_scalar_wave(v == u_star, v, ix, &sh_ctrl[5], lane, emit_fn);
            }
        }
        return u_star;
    }

    // Pass 3B (cnt1 > 3968, e.g. AllEqual / AllZero): 10-bit 1024-bin hist + emit.
    smem_u32[tid] = 0u;
    __syncthreads();
    uint32_t zlow = 0u;
    auto acc_p3 = [&](uint32_t v) {
        if (v != 0u && (v >> 10) == prefix22) {
            const uint32_t lo = v & 1023u;
            if (lo == 0u) ++zlow;
            else atomicAdd(&smem_u32[lo], 1u);
        }
    };
    for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
        emit_uint4_wave(v4, i,
                        v4.x != 0u && (v4.x >> 21) == b0 && (v4.x >> 10) > prefix22,
                        v4.y != 0u && (v4.y >> 21) == b0 && (v4.y >> 10) > prefix22,
                        v4.z != 0u && (v4.z >> 21) == b0 && (v4.z >> 10) > prefix22,
                        v4.w != 0u && (v4.w >> 21) == b0 && (v4.w >> 10) > prefix22,
                        &sh_ctrl[4], lane, emit_fn);
        acc_p3(v4.x); acc_p3(v4.y); acc_p3(v4.z); acc_p3(v4.w);
    }
    for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
        const uint32_t v = vals[i];
        emit_scalar_wave(v != 0u && (v >> 21) == b0 && (v >> 10) > prefix22, v, i, &sh_ctrl[4], lane, emit_fn);
        acc_p3(v);
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) zlow += __shfl_xor(zlow, off, 64);
    if (lane == 0 && zlow > 0u) atomicAdd(&smem_u32[0], zlow);
    __syncthreads();

    find_bin_1024(smem_u32, rem2, sh_h128, sh_ctrl, tid, lane, wave);
    const uint32_t b2 = sh_ctrl[0], gt2 = sh_ctrl[1];
    const uint32_t u_star = (prefix22 << 10) | b2;
    if (tid == 0) sh_ctrl[5] = gt0 + gt1 + gt2;
    __syncthreads();

    for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&vals[i]);
        emit_uint4_wave(v4, i,
                        v4.x != 0u && (v4.x >> 10) == prefix22 && v4.x > u_star,
                        v4.y != 0u && (v4.y >> 10) == prefix22 && v4.y > u_star,
                        v4.z != 0u && (v4.z >> 10) == prefix22 && v4.z > u_star,
                        v4.w != 0u && (v4.w >> 10) == prefix22 && v4.w > u_star,
                        &sh_ctrl[4], lane, emit_fn);
        emit_uint4_wave(v4, i,
                        v4.x == u_star, v4.y == u_star, v4.z == u_star, v4.w == u_star,
                        &sh_ctrl[5], lane, emit_fn);
    }
    for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
        const uint32_t v = vals[i];
        emit_scalar_wave(v != 0u && (v >> 10) == prefix22 && v > u_star, v, i, &sh_ctrl[4], lane, emit_fn);
        emit_scalar_wave(v == u_star, v, i, &sh_ctrl[5], lane, emit_fn);
    }
    return u_star;
}

// Cold exact 3-pass overflow fallback inside 1024-thread Stage 2 (waves 0..3 run MLS, all 1024 hit barriers).
template <int Heads, int Page>
__device__ __noinline__ void stage2_overflow_exact_topk(
    const PagedMqaTopkArgs& a, int row, int batch, int start, int end,
    uint8_t* lds_mls, uint32_t* hist, uint32_t* sh_ctrl) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int Tiles = Page / 16;
    constexpr int wave_tokens = Page;
    constexpr int cta_tokens = 4 * wave_tokens;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool active_out = (lane & 15) < 4;
    const int local_tok = ((lane >> 4) << 2) | (lane & 3);

    f8x16_t q[1][head_tiles][2];
    float weights[1][head_tiles];
    load_q_rows_8k_lds<Heads, 1>(a.q, a.weights, row, a.total_rows, lds_mls, q, weights);

    const int* table = a.table + int64_t(batch) * a.table_stride;
    uint8_t* scratch = lds_mls + (wave & 3) * 2048;
    const int first_blk = start / cta_tokens;
    const int last_blk = (end + cta_tokens - 1) / cta_tokens;
    const uint32_t K = static_cast<uint32_t>(a.topk);
    int* out_row = a.out_indices + int64_t(row) * a.topk;

    auto transform_idx = [&](int tok) -> int {
        if (!a.src_page_table) return tok;
        if (tok < 0 || tok >= a.src_table_cols) return -1;
        const int tbl_row = a.src_table_per_row ? row : batch;
        return a.src_page_table[int64_t(tbl_row) * a.src_table_stride + tok];
    };

    auto scan_pages = [&](auto&& on_token) {
        if (wave >= 4) return;
        for (int blk = first_blk; blk < last_blk; ++blk) {
            const int wave_first = blk * cta_tokens + wave * wave_tokens;
            const int lp = wave_first >> a.page_shift;
            const int pp = (wave_first < end && lp < a.table_cols)
                ? __builtin_amdgcn_readfirstlane(table[lp]) : -1;
            if (pp < 0) continue;
            const uint8_t* page_data = a.kv + int64_t(pp) * a.kv_stride;
            const float* sf = reinterpret_cast<const float*>(page_data + Page * 128);
            #pragma nounroll
            for (int st = 0; st < Tiles; ++st) {
                topk_load_mls_tile(page_data + st * 16 * 128, scratch);
                PAGED_MQA_TOPK_WAIT("s_waitcnt vmcnt(0)");
                f8x16_t k_frag[2];
                k_frag[0] = topk_read_mls_tile(scratch);
                k_frag[1] = topk_read_mls_tile(scratch + 1024);
                PAGED_MQA_TOPK_WAIT("s_waitcnt lgkmcnt(0)");
                const float v = score_fp8_mls_single_scatter<head_tiles, 0>(q[0], k_frag, weights[0], odd, hi2);
                const int tok = st * 16 + local_tok;
                const int n = wave_first + tok;
                if (active_out && n >= start && n < end) {
                    on_token(float_to_ordered_u32(v * sf[tok]), n);
                }
            }
        }
    };

    auto find_nbins = [&](uint32_t target, int nbins) {
        if (tid < 64) {
            if (lane == 0) { sh_ctrl[0] = 0u; sh_ctrl[1] = 0u; sh_ctrl[2] = 0u; }
            uint32_t running = 0u;
            bool done = false;
            #pragma nounroll
            for (int base = nbins - 1; base >= 0; base -= 64) {
                const uint32_t own = hist[base - lane];
                uint32_t ps = own;
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    const uint32_t left = __shfl_up(ps, off, 64);
                    if (lane >= off) ps += left;
                }
                const uint32_t total = running + ps;
                const uint64_t hit = __ballot(total >= target);
                if (hit && !done) {
                    const int w = ffs_lane(hit);
                    const uint32_t incl = __shfl(total, w, 64);
                    const uint32_t w_own = __shfl(own, w, 64);
                    if (lane == 0) {
                        sh_ctrl[0] = static_cast<uint32_t>(base - w);
                        sh_ctrl[1] = incl - w_own;
                        sh_ctrl[2] = w_own;
                    }
                    done = true;
                }
                running = __shfl(total, 63, 64);
            }
        }
        __syncthreads();
    };

    for (int i = tid; i < 2048; i += 1024) hist[i] = 0u;
    __syncthreads();
    scan_pages([&](uint32_t u, int) { atomicAdd(&hist[u >> 21], 1u); });
    __syncthreads();
    find_nbins(K, 2048);
    const uint32_t b0 = sh_ctrl[0], gt0 = sh_ctrl[1], cnt0 = sh_ctrl[2];

    uint32_t u_star = b0 << 21;
    uint32_t num_gt = gt0;
    bool exact_all = (gt0 + cnt0 == K);

    if (!exact_all) {
        const uint32_t rem1 = K - gt0;
        for (int i = tid; i < 2048; i += 1024) hist[i] = 0u;
        __syncthreads();
        scan_pages([&](uint32_t u, int) {
            if ((u >> 21) == b0) atomicAdd(&hist[(u >> 10) & 2047u], 1u);
        });
        __syncthreads();
        find_nbins(rem1, 2048);
        const uint32_t b1 = sh_ctrl[0], gt1 = sh_ctrl[1], cnt1 = sh_ctrl[2];
        u_star = (b0 << 21) | (b1 << 10);
        num_gt = gt0 + gt1;
        exact_all = (gt1 + cnt1 == rem1);

        if (!exact_all) {
            const uint32_t rem2 = rem1 - gt1;
            const uint32_t p22 = (b0 << 11) | b1;
            for (int i = tid; i < 1024; i += 1024) hist[i] = 0u;
            __syncthreads();
            scan_pages([&](uint32_t u, int) {
                if ((u >> 10) == p22) atomicAdd(&hist[u & 1023u], 1u);
            });
            __syncthreads();
            find_nbins(rem2, 1024);
            const uint32_t b2 = sh_ctrl[0], gt2 = sh_ctrl[1];
            u_star = (b0 << 21) | (b1 << 10) | b2;
            num_gt = gt0 + gt1 + gt2;
        }
    }

    if (tid == 0) {
        sh_ctrl[0] = 0u;
        sh_ctrl[1] = num_gt;
    }
    __syncthreads();
    scan_pages([&](uint32_t u, int n) {
        if (exact_all) {
            if (u >= u_star) {
                const uint32_t p = atomicAdd(&sh_ctrl[0], 1u);
                if (p < K) out_row[p] = transform_idx(n);
            }
        } else {
            if (u > u_star) {
                const uint32_t p = atomicAdd(&sh_ctrl[0], 1u);
                if (p < K) out_row[p] = transform_idx(n);
            } else if (u == u_star) {
                const uint32_t p = atomicAdd(&sh_ctrl[1], 1u);
                if (p < K) out_row[p] = transform_idx(n);
            }
        }
    });
}

#undef PAGED_MQA_TOPK_WAIT
#endif // __gfx938__

// ============================================================================
// Global Kernels: Stage 0A, Stage 0B, Stage 1, Stage 2
// ============================================================================
template <int Heads, int Page, int Tiles, bool IsStage1, typename ArgsT>
__global__ __launch_bounds__(256) void paged_mqa_topk_score_group_kernel(ArgsT a) {
#if defined(__gfx938__)
    bool batch_shared = (Heads <= 32) && (a.batch_size >= 3);
    if (batch_shared) {
        const auto group_shares = [&](int r0) {
            if (a.context.data[r0] <= 0 || a.context.data[r0 + 1] <= 0 || a.context.data[r0 + 2] <= 0) {
                return false;
            }
            const int p0 = __builtin_amdgcn_readfirstlane(a.table[int64_t(r0) * a.table_stride]);
            const int p1 = __builtin_amdgcn_readfirstlane(a.table[int64_t(r0 + 1) * a.table_stride]);
            const int p2 = __builtin_amdgcn_readfirstlane(a.table[int64_t(r0 + 2) * a.table_stride]);
            return p0 >= 0 && p0 == p1 && p1 == p2;
        };
        if (a.batch_size >= 6) {
            const int mid = ((a.batch_size / 2) / 3) * 3;
            batch_shared = group_shares(0) && group_shares(mid);
        } else {
            batch_shared = group_shares(0);
        }
    }
    if constexpr (Heads <= 32) {
        if (batch_shared) {
            TopkGroupPageRange<3, Page, IsStage1, ArgsT> work(a);
            int grp, first, last;
            while (work.next(grp, first, last)) {
                score_shared_group3_8k<Heads, Page, Tiles, IsStage1>(a, grp * 3, first, last);
            }
            return;
        }
    }
    TopkGroupPageRange<1, Page, IsStage1, ArgsT> work(a);
    int row, first, last;
    while (work.next(row, first, last)) {
        score_single_row_8k<Heads, Page, Tiles, IsStage1>(a, row, first, last);
    }
#endif
}

template <int Heads, int Page, int Tiles, int Queries, bool IsStage1, typename ArgsT>
__global__ __launch_bounds__(256) void paged_mqa_topk_score_multiquery_kernel(ArgsT a) {
#if defined(__gfx938__)
    TopkMultiQueryPageRange<Queries, Page, IsStage1, ArgsT> work(a);
    const int gpr = work.groups_per_req();
    int u, first, last;
    while (work.next(u, first, last)) {
        const int req = (gpr == 1) ? u : (u / gpr);
        const int q0 = (u - req * gpr) * Queries;
        const int rem = a.next_n - q0;
        if constexpr (Queries == 4) {
            if (rem >= 4) {
                score_multiquery_8k<Heads, Page, Tiles, 4, IsStage1>(a, req, q0, first, last);
                continue;
            }
            if (rem == 3) {
                score_multiquery_8k<Heads, Page, Tiles, 3, IsStage1>(a, req, q0, first, last);
                continue;
            }
        }
        if (rem >= 2) {
            score_multiquery_8k<Heads, Page, Tiles, 2, IsStage1>(a, req, q0, first, last);
        } else {
            score_multiquery_8k<Heads, Page, Tiles, 1, IsStage1>(a, req, q0, first, last);
        }
    }
#endif
}

// Stage 0B (1024 threads/CTA, 32 KiB LDS): Exact Top-K of probed pages + freeze tau.
__global__ __launch_bounds__(1024) void paged_mqa_topk_probe_select_kernel(PagedMqaTopkArgs a) {
#if defined(__gfx938__)
    const int row = blockIdx.x;
    if (row >= a.total_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int batch = (a.next_n == 1) ? row : (row / a.next_n);
    const int q_idx = (a.next_n == 1) ? 0 : (row - batch * a.next_n);
    const RowPlan rp = make_row_plan_rt(a, batch, q_idx);
    const int valid_len = ::max(0, rp.end - rp.start);
    const int K_i = a.topk;
    const uint32_t K = static_cast<uint32_t>(K_i);
    int* out_row = a.out_indices + int64_t(row) * K_i;
    uint32_t* meta = a.row_meta ? (a.row_meta + int64_t(row) * kTopkMetaStride) : nullptr;

    auto transform_idx = [&](int tok) -> int {
        if (!a.src_page_table) return tok;
        if (tok < 0 || tok >= a.src_table_cols) return -1;
        const int tbl_row = a.src_table_per_row ? row : batch;
        return a.src_page_table[int64_t(tbl_row) * a.src_table_stride + tok];
    };

    if (valid_len <= K_i) {
        for (int i = tid; i < K_i; i += static_cast<int>(blockDim.x)) {
            out_row[i] = (i < valid_len) ? transform_idx(rp.start + i) : -1;
        }
        if (meta && tid == 0) {
            meta[0] = 0u; meta[1] = 0u; meta[2] = 0u; meta[3] = 1u;
        }
        return;
    }

    extern __shared__ __align__(1024) uint32_t smem_u32[];

    const uint32_t M0 = static_cast<uint32_t>(rp.p_probe * a.page_size);
    const uint32_t* pval = a.probe_val + int64_t(row) * a.probe_cap;
    const bool direct_out = (rp.p_rem == 0) || (a.cand_val == nullptr);
    uint32_t* cval = direct_out ? nullptr : (a.cand_val + int64_t(row) * a.cand_cap);
    int* cidx = direct_out ? nullptr : (a.cand_idx + int64_t(row) * a.cand_cap);
    const int page_mask = a.page_size - 1;

    auto emit_probe = [&](uint32_t u, uint32_t idx, uint32_t p) {
        if (p < K) {
            const int j = static_cast<int>(idx >> a.page_shift);
            const int local_tok = static_cast<int>(idx & static_cast<uint32_t>(page_mask));
            const int orig_tok = ((rp.p_begin + (j << rp.d_shift)) << a.page_shift) + local_tok;
            if (direct_out) {
                out_row[p] = transform_idx(orig_tok);
            } else {
                cval[p] = u;
                cidx[p] = orig_tok;
            }
        }
    };

    const uint32_t u_star = radix_select_emit_1024(
        pval, M0, K, smem_u32, tid, lane, wave, emit_probe);

    if (meta && tid == 0) {
        meta[0] = K;
        meta[1] = u_star;
        meta[2] = 0u;
        meta[3] = direct_out ? 1u : 0u;
    }
#endif
}

// Stage 2 (1024 threads/CTA, 32 KiB LDS): Final exact TopK over surviving L2 candidates + overflow fallback.
template <int Heads, int Page>
__global__ __launch_bounds__(1024) void paged_mqa_topk_stage2_kernel(PagedMqaTopkArgs a) {
#if defined(__gfx938__)
    const int row = blockIdx.x;
    if (row >= a.total_rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int batch = (a.next_n == 1) ? row : (row / a.next_n);
    const int q_idx = (a.next_n == 1) ? 0 : (row - batch * a.next_n);
    const int end = ::max(0, a.context.limit(batch, q_idx, a.next_n));
    const int start = a.row_starts ? ::max(0, a.row_starts[row]) : 0;
    const int valid_len = ::max(0, end - start);
    const int K_i = a.topk;
    const uint32_t K = static_cast<uint32_t>(K_i);
    int* out_row = a.out_indices + int64_t(row) * K_i;

    auto transform_idx = [&](int tok) -> int {
        if (!a.src_page_table) return tok;
        if (tok < 0 || tok >= a.src_table_cols) return -1;
        const int tbl_row = a.src_table_per_row ? row : batch;
        return a.src_page_table[int64_t(tbl_row) * a.src_table_stride + tok];
    };

    if (valid_len <= K_i) {
        for (int i = tid; i < K_i; i += static_cast<int>(blockDim.x)) {
            out_row[i] = (i < valid_len) ? transform_idx(start + i) : -1;
        }
        return;
    }

    const uint32_t* meta = a.row_meta + int64_t(row) * kTopkMetaStride;
    if (meta[3] != 0u) return;

    extern __shared__ __align__(1024) uint32_t smem_u32[];

    if (meta[2] != 0u) {
        uint8_t* lds_mls = reinterpret_cast<uint8_t*>(smem_u32);
        uint32_t* hist = smem_u32 + 2048;
        uint32_t* sh_ctrl = smem_u32 + 4096;
        stage2_overflow_exact_topk<Heads, Page>(a, row, batch, start, end, lds_mls, hist, sh_ctrl);
        return;
    }

    const uint32_t N = ::min(meta[0], a.cand_cap);
    const uint32_t* cval = a.cand_val + int64_t(row) * a.cand_cap;
    const int* cidx = a.cand_idx + int64_t(row) * a.cand_cap;

    if (N <= K) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < K; i += 1024u) {
            out_row[i] = (i < N) ? transform_idx(cidx[i]) : -1;
        }
        return;
    }

    auto emit_final = [&](uint32_t, uint32_t idx, uint32_t p) {
        if (p < K) out_row[p] = transform_idx(cidx[idx]);
    };

    // Fast Stage 2 delta-shifted path: all N candidates satisfy cval[i] >= tau_floor (upper tail!),
    // so bin = min(2047, (v - tau_floor) >> 13) spreads candidates across all 2048 LDS bins
    // (0 bank conflicts, cnt0 << 3968 -> guaranteed 2-pass + 13-bit in-LDS resolve!).
    const uint32_t tau_floor = meta[1];
    constexpr uint32_t kMaxTie = 3968u;
    uint32_t* sh_ctrl = smem_u32 + 7936;
    uint32_t* sh_h128 = smem_u32 + 7944;
    const uint32_t n4 = N & ~3u;
    constexpr uint32_t stride4 = 1024u * 4u;

    #pragma unroll
    for (int k = 0; k < 8; ++k) smem_u32[tid + k * 1024] = 0u;
    __syncthreads();
    const uint32_t bank4 = static_cast<uint32_t>(lane & 3);
    auto acc_s2 = [&](uint32_t v) {
        const uint32_t d = (v >= tau_floor) ? (v - tau_floor) : 0u;
        const uint32_t bin = (d >= (2047u << 13)) ? 2047u : (d >> 13);
        atomicAdd(&smem_u32[(bin << 2) | bank4], 1u);
    };
    for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
        const uint4 v4 = *reinterpret_cast<const uint4*>(&cval[i]);
        acc_s2(v4.x); acc_s2(v4.y); acc_s2(v4.z); acc_s2(v4.w);
    }
    for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
        acc_s2(cval[i]);
    }
    __syncthreads();
    const uint32_t p0 = static_cast<uint32_t>(tid) << 2;
    const uint32_t p1 = static_cast<uint32_t>(tid + 1024) << 2;
    const uint32_t s0 = smem_u32[p0] + smem_u32[p0 + 1] + smem_u32[p0 + 2] + smem_u32[p0 + 3];
    const uint32_t s1 = smem_u32[p1] + smem_u32[p1 + 1] + smem_u32[p1 + 2] + smem_u32[p1 + 3];
    __syncthreads();
    smem_u32[tid] = s0;
    smem_u32[tid + 1024] = s1;
    __syncthreads();

    find_bin_2048(smem_u32, K, sh_h128, sh_ctrl, tid, lane, wave);
    const uint32_t b0 = sh_ctrl[0], gt0 = sh_ctrl[1], cnt0 = sh_ctrl[2];

    if (b0 < 2047u && (((b0 + 1u) << 13) <= (0xffffffffu - tau_floor)) &&
        (gt0 + cnt0 == K || cnt0 <= kMaxTie)) {
        const uint32_t lo_cut = tau_floor + (b0 << 13);
        const uint32_t hi_cut = tau_floor + ((b0 + 1u) << 13);
        if (gt0 + cnt0 == K) {
            if (tid == 0) sh_ctrl[4] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(&cval[i]);
                emit_uint4_wave(v4, i, v4.x >= lo_cut, v4.y >= lo_cut, v4.z >= lo_cut, v4.w >= lo_cut,
                                &sh_ctrl[4], lane, emit_final);
            }
            for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
                const uint32_t v = cval[i];
                emit_scalar_wave(v >= lo_cut, v, i, &sh_ctrl[4], lane, emit_final);
            }
            return;
        }
        // Compact cnt0 <= 3968 into LDS and resolve exact 13-bit delta in 2 fast 7+6 bit LDS passes!
        uint32_t* tie_u = smem_u32;
        uint32_t* tie_idx = smem_u32 + kMaxTie;
        if (tid == 0) { sh_ctrl[4] = 0u; sh_ctrl[5] = 0u; }
        __syncthreads();
        auto push_tie_s2 = [&](uint32_t u, uint32_t idx, uint32_t p) {
            if (p < kMaxTie) { tie_u[p] = u - lo_cut; tie_idx[p] = idx; }
        };
        for (uint32_t i = static_cast<uint32_t>(tid) * 4u; i < n4; i += stride4) {
            const uint4 v4 = *reinterpret_cast<const uint4*>(&cval[i]);
            emit_uint4_wave(v4, i, v4.x >= hi_cut, v4.y >= hi_cut, v4.z >= hi_cut, v4.w >= hi_cut,
                            &sh_ctrl[4], lane, emit_final);
            emit_uint4_wave(v4, i,
                            v4.x >= lo_cut && v4.x < hi_cut, v4.y >= lo_cut && v4.y < hi_cut,
                            v4.z >= lo_cut && v4.z < hi_cut, v4.w >= lo_cut && v4.w < hi_cut,
                            &sh_ctrl[5], lane, push_tie_s2);
        }
        for (uint32_t i = n4 + static_cast<uint32_t>(tid); i < N; i += 1024u) {
            const uint32_t v = cval[i];
            emit_scalar_wave(v >= hi_cut, v, i, &sh_ctrl[4], lane, emit_final);
            emit_scalar_wave(v >= lo_cut && v < hi_cut, v, i, &sh_ctrl[5], lane, push_tie_s2);
        }
        __syncthreads();
        const uint32_t tn = ::min(sh_ctrl[5], kMaxTie);
        const uint32_t rem1 = K - gt0;
        if (tid < 128) sh_h128[tid] = 0u;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
            atomicAdd(&sh_h128[(tie_u[i] >> 6) & 127u], 1u);
        }
        __syncthreads();
        find_bin_128(sh_h128, rem1, sh_ctrl, tid);
        const uint32_t ba = sh_ctrl[0], gta = sh_ctrl[1], cnta = sh_ctrl[2];
        uint32_t d_star = ba << 6;
        uint32_t total_gt = gt0 + gta;
        bool exact_low = (gta + cnta == rem1);
        if (!exact_low) {
            const uint32_t rem2 = rem1 - gta;
            if (tid < 64) sh_h128[tid] = 0u;
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
                const uint32_t d = tie_u[i];
                if (((d >> 6) & 127u) == ba) atomicAdd(&sh_h128[d & 63u], 1u);
            }
            __syncthreads();
            if (tid < 64) {
                const uint32_t own = sh_h128[63 - lane];
                uint32_t ps = own;
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    const uint32_t left = __shfl_up(ps, off, 64);
                    if (lane >= off) ps += left;
                }
                const uint64_t hit = __ballot(ps >= rem2);
                if (hit) {
                    const int w = ffs_lane(hit);
                    const uint32_t incl = __shfl(ps, w, 64);
                    const uint32_t w_own = __shfl(own, w, 64);
                    if (lane == 0) { sh_ctrl[0] = static_cast<uint32_t>(63 - w); sh_ctrl[1] = incl - w_own; }
                } else if (lane == 0) { sh_ctrl[0] = 0u; sh_ctrl[1] = 0u; }
            }
            __syncthreads();
            d_star = (ba << 6) | sh_ctrl[0];
            total_gt = gt0 + gta + sh_ctrl[1];
        }
        if (tid == 0) sh_ctrl[5] = total_gt;
        __syncthreads();
        for (uint32_t i = static_cast<uint32_t>(tid); i < tn; i += 1024u) {
            const uint32_t d = tie_u[i];
            const uint32_t ix = tie_idx[i];
            if (exact_low) {
                emit_scalar_wave(d >= d_star, d, ix, &sh_ctrl[4], lane, emit_final);
            } else {
                emit_scalar_wave(d > d_star, d, ix, &sh_ctrl[4], lane, emit_final);
                emit_scalar_wave(d == d_star, d, ix, &sh_ctrl[5], lane, emit_final);
            }
        }
        return;
    }

    (void)radix_select_emit_1024(cval, N, K, smem_u32, tid, lane, wave, emit_final);
#endif
}

inline dim3 topk_score_persistent_grid(
    dim3 full, int device, int heads, int next_n, bool is_stage1) {
    // Match exact gfx938 physical VGPR residency steps (768 VGPRs/SIMD, 8 KiB LDS)
    // to eliminate 64-CU 2nd-wave quantization tails on every specialization.
    static thread_local int cached_dev = -1;
    static thread_local int cached_cus = 0;
    if (cached_dev != device) {
        hipDeviceProp_t props{};
        TORCH_CHECK(hipGetDeviceProperties(&props, device) == hipSuccess && props.multiProcessorCount > 0,
                    "fp8_paged_mqa_logits_topk: cannot query device properties");
        cached_dev = device;
        cached_cus = props.multiProcessorCount;
    }
    int ctas_per_cu = 8;
    if (next_n == 1) {
        ctas_per_cu = (heads == 32) ? 6 : 8;
    } else if (heads <= 16) {
        ctas_per_cu = 7;
    } else if (heads == 32 && next_n == 2) {
        ctas_per_cu = 6;
    } else {
        ctas_per_cu = is_stage1 ? 5 : 6;
    }
    return dim3(static_cast<unsigned>(
        std::min<uint64_t>(uint64_t(full.x) * full.y, uint64_t(cached_cus) * ctas_per_cu)));
}

} // namespace

torch::Tensor launch_paged_mqa_logits_topk_fp8_gfx938(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int topk,
    int max_model_len,
    const std::optional<torch::Tensor>& row_starts,
    const std::optional<torch::Tensor>& src_page_table,
    const std::optional<torch::Tensor>& out_indices) {
    const int batch_size = static_cast<int>(q.size(0));
    const int next_n = static_cast<int>(q.size(1));
    const int heads = static_cast<int>(q.size(2));
    const int page_size = static_cast<int>(cache.size(1));
    const int total_rows = batch_size * next_n;
    const int table_cols = static_cast<int>(block_table.size(1));
    const int64_t table_cap_tokens = int64_t(table_cols) * page_size;
    const int64_t max_width = (max_model_len > 0)
        ? std::min<int64_t>(max_model_len, table_cap_tokens)
        : table_cap_tokens;
    TORCH_CHECK(max_width > 0 && max_width <= INT_MAX,
                "fp8_paged_mqa_logits_topk: effective max_context_len must be in (0, INT_MAX]");
    TORCH_CHECK(page_size == 32 || page_size == 64,
                "fp8_paged_mqa_logits_topk: page_size must be 32 or 64, got ", page_size);
    TORCH_CHECK(paged_mqa_logits_fp8_aligned(q, cache) && (cache.stride(0) % 4 == 0),
                "fp8_paged_mqa_logits_topk: Q and KV cache must be 4-byte aligned");

    auto out = out_indices ? *out_indices
                           : torch::empty({total_rows, topk}, q.options().dtype(at::kInt));
    const auto stream = at::hip::getCurrentHIPStream();
    const int page_shift = (page_size == 64) ? 6 : 5;

    const int* src_tbl_ptr = nullptr;
    int64_t src_tbl_stride = 0;
    int src_tbl_cols = 0;
    int src_tbl_per_row = 0;
    if (src_page_table) {
        src_tbl_ptr = src_page_table->data_ptr<int>();
        src_tbl_stride = src_page_table->stride(0);
        src_tbl_cols = static_cast<int>(src_page_table->size(1));
        src_tbl_per_row = (src_page_table->size(0) == total_rows && next_n > 1) ? 1 : 0;
    }

    const int64_t max_pages = (max_width + page_size - 1) / page_size;
    const bool short_only = (max_width <= topk);
    const int d_max = 1 << row_probe_shift(static_cast<int>(max_pages), topk, page_size);
    const bool probe_only = (!short_only) && (d_max == 1);

    torch::Tensor scratch_t;
    uint32_t probe_cap = 0u;
    uint32_t cand_cap = 0u;
    uint32_t* meta_ptr = nullptr;
    uint32_t* probe_ptr = nullptr;
    uint32_t* cval_ptr = nullptr;
    int* cidx_ptr = nullptr;
    dim3 stage0_grid(1), stage1_grid(1);

    if (!short_only) {
        const auto i32_opts = q.options().dtype(at::kInt);
        const int64_t probe_cap64 = max_probe_tokens_for_width(max_pages, topk, page_size);
        probe_cap = static_cast<uint32_t>(probe_cap64);

        const int64_t probe_tiles = (probe_cap64 / page_size + 3) / 4;
        const dim3 full0(static_cast<unsigned>(std::max<int64_t>(1, probe_tiles)), static_cast<unsigned>(total_rows));
        stage0_grid = topk_score_persistent_grid(full0, q.get_device(), heads, next_n, false);

        if (probe_only) {
            const int64_t probe_elems = int64_t(total_rows) * probe_cap64;
            scratch_t = torch::empty({probe_elems}, i32_opts);
            probe_ptr = reinterpret_cast<uint32_t*>(scratch_t.data_ptr());
        } else {
            const int64_t rem_tiles = (max_pages + 3) / 4;
            const dim3 full1(static_cast<unsigned>(std::max<int64_t>(1, rem_tiles)), static_cast<unsigned>(total_rows));
            stage1_grid = topk_score_persistent_grid(full1, q.get_device(), heads, next_n, true);

            int64_t cand_cap64 = std::max<int64_t>(int64_t(16384), int64_t(d_max * 2 + 4) * topk);
            cand_cap64 = std::min<int64_t>(cand_cap64, max_width);
            const int64_t max_cap_mem = std::max<int64_t>(
                int64_t(topk) * 2, (512LL * 1024 * 1024) / (int64_t(total_rows) * 8));
            cand_cap64 = std::min(cand_cap64, max_cap_mem);
            cand_cap64 = std::max<int64_t>(cand_cap64, std::min<int64_t>(max_width, int64_t(topk) * 2));
            cand_cap64 = ((cand_cap64 + 15) / 16) * 16; // 64-byte row alignment for uint4 loads
            cand_cap = static_cast<uint32_t>(cand_cap64);

            const int64_t meta_elems = ((int64_t(total_rows) * kTopkMetaStride + 31) / 32) * 32;
            const int64_t probe_elems = ((int64_t(total_rows) * probe_cap64 + 31) / 32) * 32;
            const int64_t cand_elems = ((int64_t(total_rows) * cand_cap64 + 31) / 32) * 32;
            scratch_t = torch::empty({meta_elems + probe_elems + 2 * cand_elems}, i32_opts);
            auto* base_u32 = reinterpret_cast<uint32_t*>(scratch_t.data_ptr());
            meta_ptr = base_u32;
            probe_ptr = base_u32 + meta_elems;
            cval_ptr = probe_ptr + probe_elems;
            cidx_ptr = reinterpret_cast<int*>(cval_ptr + cand_elems);
        }
    }

    const PagedMqaTopkArgs args{
        static_cast<const uint8_t*>(q.data_ptr()),
        cache.data_ptr<uint8_t>(),
        weights.data_ptr<float>(),
        paged_mqa_context(context_lens, static_cast<int>(max_width)),
        row_starts ? row_starts->data_ptr<int>() : nullptr,
        block_table.data_ptr<int>(),
        src_tbl_ptr,
        out.data_ptr<int>(),
        meta_ptr,
        probe_ptr,
        cval_ptr,
        cidx_ptr,
        int64_t(cache.stride(0)),
        int64_t(block_table.stride(0)),
        src_tbl_stride,
        src_tbl_cols,
        src_tbl_per_row,
        batch_size,
        next_n,
        total_rows,
        page_size,
        page_shift,
        table_cols,
        topk,
        probe_cap,
        cand_cap,
    };

    const PagedMqaTopkProbeArgs s0_args{
        args.q, args.kv, args.weights, args.context, args.row_starts, args.table,
        args.probe_val, args.kv_stride, args.table_stride, args.batch_size, args.next_n,
        args.table_cols, args.topk, args.probe_cap,
    };
    const PagedMqaTopkStage1Args s1_args{
        args.q, args.kv, args.weights, args.context, args.row_starts, args.table,
        args.row_meta, args.cand_val, args.cand_idx, args.kv_stride, args.table_stride,
        args.batch_size, args.next_n, args.table_cols, args.topk, args.cand_cap,
    };

    if (short_only) {
        hipLaunchKernelGGL(paged_mqa_topk_probe_select_kernel,
                           dim3(static_cast<unsigned>(total_rows)), dim3(256), 0, stream, args);
    } else {
        DISPATCH_NUM_HEADS(heads, NUM_HEADS, [&] {
            auto launch_pipeline = [&]<int Page>() {
                constexpr int Tiles = Page / 16;
                auto launch_scorer = [&]<bool IsStage1, typename ScoreArgsT>(dim3 grid, const ScoreArgsT& sargs) {
                    if (next_n == 1) {
                        hipLaunchKernelGGL((paged_mqa_topk_score_group_kernel<NUM_HEADS, Page, Tiles, IsStage1, ScoreArgsT>),
                                           grid, dim3(256), 8192, stream, sargs);
                    } else if constexpr (NUM_HEADS <= 32) {
                        if (next_n >= 3) {
                            hipLaunchKernelGGL((paged_mqa_topk_score_multiquery_kernel<NUM_HEADS, Page, Tiles, 4, IsStage1, ScoreArgsT>),
                                               grid, dim3(256), 8192, stream, sargs);
                        } else {
                            hipLaunchKernelGGL((paged_mqa_topk_score_multiquery_kernel<NUM_HEADS, Page, Tiles, 2, IsStage1, ScoreArgsT>),
                                               grid, dim3(256), 8192, stream, sargs);
                        }
                    } else {
                        hipLaunchKernelGGL((paged_mqa_topk_score_multiquery_kernel<NUM_HEADS, Page, Tiles, 2, IsStage1, ScoreArgsT>),
                                           grid, dim3(256), 8192, stream, sargs);
                    }
                };

                launch_scorer.template operator()<false>(stage0_grid, s0_args);
                hipLaunchKernelGGL(paged_mqa_topk_probe_select_kernel,
                                   dim3(static_cast<unsigned>(total_rows)), dim3(1024), 32768, stream, args);
                if (!probe_only) {
                    launch_scorer.template operator()<true>(stage1_grid, s1_args);
                    hipLaunchKernelGGL((paged_mqa_topk_stage2_kernel<NUM_HEADS, Page>),
                                       dim3(static_cast<unsigned>(total_rows)), dim3(1024), 32768, stream, args);
                }
            };
            if (page_size == 64) {
                launch_pipeline.template operator()<64>();
            } else {
                launch_pipeline.template operator()<32>();
            }
        });
    }

    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "fp8_paged_mqa_logits_topk launch failed: ", hipGetErrorString(error));
    return out;
}

} // namespace deepgemm
