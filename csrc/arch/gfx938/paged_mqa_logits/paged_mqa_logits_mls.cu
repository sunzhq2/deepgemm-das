// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits_mls.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include <algorithm>

namespace deepgemm {
#if defined(__gfx938__)
__device__ __forceinline__ void load_mls_tile(const uint8_t* src, uint8_t* dst, uint32_t filtered_rows = 0u) {
    matrix_load_128x16_b8_t(dst, make_mls_128x16_b8_srsrc(src, 128, filtered_rows));
}

__device__ __forceinline__ deepgemm::f8x16_t read_mls_tile(uint8_t* data) {
    return __builtin_bit_cast(deepgemm::f8x16_t, ds_read_matrix_trans_b8(data));
}

#define PAGED_MQA_MLS_WAIT(OP)                              \
    do {                                                    \
        __builtin_amdgcn_sched_barrier(0);                  \
        asm volatile(OP ::: "memory");                      \
        __builtin_amdgcn_sched_barrier(0);                  \
    } while (0)

// Packed single-query MLS kernel (strictly 8 KiB LDS -> 8 CTAs/CU = 32 waves/CU):
// Uses 4-subtile lane-shifted butterfly (1 VGPR output, 1 ds_write per wave) + wave-private
// scratch LDS reuse for 64-lane 256B coalesced global stores.
template <int Heads, int Tiles, bool Persistent>
__device__ __forceinline__ void score_mls(
    const PagedMqaFp8PackedArgs& a, int batch, int first_tile, int last_tile, int query) {
    static_assert(Heads == 32 || Heads == 64);
    constexpr int tile_tokens = Tiles * 64;
    constexpr int wave_tokens = Tiles * 16;
    constexpr int head_tiles = (Heads + 15) / 16;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const int q4 = (lane >> 2) & 3;
    const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
    constexpr int Page = 64;
    const int next_n = 1 << a.query_shift;
    const int query_row = batch * next_n + query;
    const uint64_t output_stride = a.width;
    constexpr uint64_t kv_stride = Page * 132;
    auto* out = a.logits + uint64_t(query_row) * output_stride;
    const int* page_table = a.table + uint64_t(batch) * a.table_stride;
    const int length = a.context.limit(batch, query, next_n);
    int first = first_tile * tile_tokens;
    if (first >= length) {
        return;
    }

    extern __shared__ __align__(1024) uint8_t smem[];
    const auto* query_data = a.q + uint64_t(query_row) * Heads * 128;
    if (wave < head_tiles)
        load_mls_tile(query_data + wave * 2048, smem + wave * 2048);
    float weights[head_tiles];
    #pragma unroll
    for (int h = 0; h < head_tiles; ++h)
        weights[h] = a.weights[query_row * Heads + h * 16 + (lane & 15)];
    const auto read_page = [&](int first_token) {
        return first_token < length ? __builtin_amdgcn_readfirstlane(page_table[first_token / Page]) : -1;
    };
    int page = read_page(first + wave * wave_tokens);
    PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
    __syncthreads();
    deepgemm::f8x16_t q_fragments[head_tiles][2];
    #pragma unroll
    for (int h = 0; h < head_tiles; ++h) {
        q_fragments[h][0] = read_mls_tile(smem + h * 2048);
        q_fragments[h][1] = read_mls_tile(smem + h * 2048 + 1024);
    }
    PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
    __syncthreads();

    uint8_t* scratch = smem + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);
    while (true) {
        const int wave_first = first + wave * wave_tokens;
        if (page >= 0) {
            const auto* page_data = a.kv + int64_t(page) * kv_stride;
            const int scale_idx = (wave_tokens == Page)
                ? lane : ((wave_first + (lane & (wave_tokens - 1))) & (Page - 1));
            const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
            const int base_row = (wave_tokens == Page) ? 0 : (wave_first & (Page - 1));
            load_mls_tile(page_data + base_row * 128, scratch);
            PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
            float res = 0.f;
            paged_mqa_static_for<0, Tiles>([&](auto st_c) {
                constexpr int tile = decltype(st_c)::value;
                deepgemm::f8x16_t k_fragments[2];
                k_fragments[0] = read_mls_tile(scratch);
                k_fragments[1] = read_mls_tile(scratch + 1024);
                PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
                if constexpr (tile + 1 < Tiles) {
                    const int next_row = (wave_tokens == Page)
                        ? ((tile + 1) * 16) : ((base_row + (tile + 1) * 16) & (Page - 1));
                    load_mls_tile(page_data + next_row * 128, scratch);
                }
                const float v = score_fp8_mls_single_scatter<head_tiles, tile>(q_fragments, k_fragments, weights, odd, hi2);
                if constexpr (tile == 0) {
                    res = v;
                } else {
                    if (q4 == tile) res = v;
                }
                if constexpr (tile + 1 < Tiles)
                    PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
            });
            if (Tiles == 4 || q4 < Tiles) {
                w_res[tok_idx] = res;
            }
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
            const int n = wave_first + lane;
            if ((Tiles == 4 || lane < wave_tokens) && n < length) {
                out[n] = w_res[lane] * scale;
            }
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
        }
        if constexpr (!Persistent) {
            break;
        }
        if (++first_tile >= last_tile) {
            break;
        }
        first = first_tile * tile_tokens;
        page = read_page(first + wave * wave_tokens);
    }
}

template <int G>
class PagedMqaGroupWorkRange {
    const int* context_;
    uint64_t max_len_;
    int tile_, batch_, num_groups_;
    int group_, first_, end_group_, end_tile_;

    __device__ __forceinline__ unsigned group_tiles(int g) const {
        if (g >= num_groups_) return 0u;
        const int r0 = g * G;
        int max_l = 0;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            if (r0 + i < batch_) {
                const int l = context_[r0 + i];
                if (l > max_l) max_l = l;
            }
        }
        const uint64_t valid = max_l > 0 ? uint64_t(max_l) : 0;
        return unsigned(((valid < max_len_ ? valid : max_len_) + tile_ - 1) / tile_);
    }

    __device__ __forceinline__ unsigned scan(unsigned value) const {
        const int lane = threadIdx.x & 63;
        for (int offset = 1; offset < 64; offset <<= 1) {
            const unsigned left = __shfl_up(value, offset, 64);
            if (lane >= offset) value += left;
        }
        return value;
    }

    __device__ __forceinline__ uint64_t uniform(uint64_t value) const {
        const unsigned lo = __builtin_amdgcn_readfirstlane(unsigned(value));
        const unsigned hi = __builtin_amdgcn_readfirstlane(unsigned(value >> 32));
        return uint64_t(lo) | (uint64_t(hi) << 32);
    }

    __device__ __forceinline__ void locate(uint64_t prefix, uint64_t previous,
                                           int base, uint64_t target,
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
    __device__ __forceinline__ PagedMqaGroupWorkRange(const int* context,
                                                      uint64_t max_len, int tile, int batch)
        : context_(context), max_len_(max_len), tile_(tile), batch_(batch),
          num_groups_((batch + G - 1) / G),
          group_(num_groups_), first_(0), end_group_(num_groups_), end_tile_(0) {
        const int lane = threadIdx.x & 63;
        const unsigned own = group_tiles(lane), first_prefix = scan(own);
        const unsigned first_sum = __shfl(first_prefix, 63, 64);
        uint64_t total = first_sum;
        for (int base = 64; base < num_groups_; base += 64)
            total += __shfl(scan(group_tiles(base + lane)), 63, 64);
        total = uniform(total);

        const unsigned count = gridDim.x, id = blockIdx.x;
        uint64_t quotient, remainder;
        if (total <= UINT32_MAX) {
            quotient = unsigned(total) / count;
            remainder = unsigned(total) % count;
        } else {
            quotient = total / count;
            remainder = total % count;
        }
        const uint64_t begin = uint64_t(id) * quotient + (id < remainder ? id : remainder);
        const uint64_t next = uint64_t(id) + 1;
        const uint64_t end = next * quotient + (next < remainder ? next : remainder);
        locate(first_prefix, first_prefix - own, 0, begin, group_, first_);
        locate(first_prefix, first_prefix - own, 0, end, end_group_, end_tile_);
        uint64_t offset = first_sum;
        for (int base = 64; base < num_groups_ && (group_ == num_groups_ || end_group_ == num_groups_); base += 64) {
            const unsigned own_b = group_tiles(base + lane), local = scan(own_b);
            const uint64_t prefix = offset + local, previous = offset + (local - own_b);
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

// Strictly 8 KiB LDS (8 CTAs/CU = 32 waves/CU!) + 4-subtile lane-shifted butterfly (1 VGPR output)
// + wave-private scratch reuse for 64-lane 256B coalesced global stores.
template <int Heads, int Page, int Tiles>
__device__ __forceinline__ void score_single_row_8k_coalesced(
    const PagedMqaFp8GroupArgs& a, int row, int first, int last) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int wave_tokens = Tiles * 16;
    constexpr int cta_tokens = 4 * wave_tokens;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const int q4 = (lane >> 2) & 3;
    const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
    const int end = a.context.limit<1>(row, 0, a.context.data[row]);
    last = ::min(last, (end + cta_tokens - 1) / cta_tokens);
    if (first >= last) return;

    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[1][head_tiles][2];
    float weights[1][head_tiles];
    load_q_rows_8k_lds<Heads, 1>(a.q, a.weights, row, a.batch_size, lds, q, weights);

    const int* table = a.table + int64_t(row) * a.table_stride;
    float* out_row = a.logits + int64_t(row) * a.logits_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);

    for (int blk = first; blk < last; ++blk) {
        const int wave_first = blk * cta_tokens + wave * wave_tokens;
        const int lp = wave_first >> a.page_shift;
        const int pp = (wave_first < end && lp < a.table_cols)
            ? __builtin_amdgcn_readfirstlane(table[lp]) : -1;
        if (pp < 0) continue;

        const uint8_t* page_data = a.kv + int64_t(pp) * a.kv_stride;
        const int scale_idx = (wave_tokens == Page)
            ? lane : ((wave_first + (lane & (wave_tokens - 1))) & (Page - 1));
        const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
        const int base_row = (wave_tokens == Page) ? 0 : (wave_first & (Page - 1));
        load_mls_tile(page_data + base_row * 128, scratch);
        PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");

        float res = 0.f;
        paged_mqa_static_for<0, Tiles>([&](auto st_c) {
            constexpr int st = decltype(st_c)::value;
            f8x16_t k[2];
            k[0] = read_mls_tile(scratch);
            k[1] = read_mls_tile(scratch + 1024);
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
            if constexpr (st + 1 < Tiles) {
                const int next_row = (wave_tokens == Page)
                    ? ((st + 1) * 16) : ((base_row + (st + 1) * 16) & (Page - 1));
                load_mls_tile(page_data + next_row * 128, scratch);
            }
            const float v = score_fp8_mls_single_scatter<head_tiles, st>(q[0], k, weights[0], odd, hi2);
            if constexpr (st == 0) {
                res = v;
            } else {
                if (q4 == st) res = v;
            }
            if constexpr (st + 1 < Tiles) {
                PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
            }
        });
        if (Tiles == 4 || q4 < Tiles) {
            w_res[tok_idx] = res;
        }
        PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
        const int n = wave_first + lane;
        if ((Tiles == 4 || lane < wave_tokens) && n < end) {
            out_row[n] = w_res[lane] * scale;
        }
        PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
    }
    __syncthreads();
}

// Strictly 8 KiB LDS, 4-subtile lane-shifted butterfly + 64-lane coalesced 256B x 3 store
// (H=32: 7 CTAs/CU, H<=16: 8 CTAs/CU on gfx938).
template <int Heads, int Page, int Tiles>
__device__ __forceinline__ void score_shared_group3_8k_coalesced(
    const PagedMqaFp8GroupArgs& a, int r0, int first, int last) {
    constexpr int head_tiles = (Heads + 15) / 16;
    constexpr int wave_tokens = Tiles * 16;
    constexpr int cta_tokens = 4 * wave_tokens;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    int ends[3];
    int max_end = 0;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        ends[i] = (r0 + i < a.batch_size) ? a.context.limit<1>(r0 + i, 0, a.context.data[r0 + i]) : 0;
        if (ends[i] > max_end) max_end = ends[i];
    }
    last = ::min(last, (max_end + cta_tokens - 1) / cta_tokens);
    if (first >= last) return;

    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[3][head_tiles][2];
    float weights[3][head_tiles];
    load_q_rows_8k_lds<Heads, 3>(a.q, a.weights, r0, a.batch_size, lds, q, weights);

    const int* t0 = a.table + int64_t(r0) * a.table_stride;
    float* out0 = a.logits + int64_t(r0) * a.logits_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res0 = reinterpret_cast<float*>(scratch);
    float* w_res1 = w_res0 + wave_tokens;
    float* w_res2 = w_res1 + wave_tokens;

    for (int blk = first; blk < last; ++blk) {
        const int wave_first = blk * cta_tokens + wave * wave_tokens;
        const int lp = wave_first >> a.page_shift;
        const bool in_tbl = lp < a.table_cols;
        const int p0 = (wave_first < ends[0] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[lp]) : -1;
        const int p1 = (wave_first < ends[1] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[a.table_stride + lp]) : -1;
        const int p2 = (wave_first < ends[2] && in_tbl) ? __builtin_amdgcn_readfirstlane(t0[2 * a.table_stride + lp]) : -1;
        const int sp = p0 >= 0 ? p0 : (p1 >= 0 ? p1 : p2);
        if (sp < 0) continue;
        const bool all_same = (p0 < 0 || p0 == sp) && (p1 < 0 || p1 == sp) && (p2 < 0 || p2 == sp);

        const int scale_idx = (wave_tokens == Page)
            ? lane : ((wave_first + (lane & (wave_tokens - 1))) & (Page - 1));
        const int base_row = (wave_tokens == Page) ? 0 : (wave_first & (Page - 1));

        if (all_same) {
            const uint8_t* page_data = a.kv + int64_t(sp) * a.kv_stride;
            const float scale = reinterpret_cast<const float*>(page_data + Page * 128)[scale_idx];
            load_mls_tile(page_data + base_row * 128, scratch);
            PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
            float res0 = 0.f, res1 = 0.f, res2 = 0.f;
            paged_mqa_static_for<0, Tiles>([&](auto st_c) {
                constexpr int st = decltype(st_c)::value;
                f8x16_t k[2];
                k[0] = read_mls_tile(scratch);
                k[1] = read_mls_tile(scratch + 1024);
                PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
                if constexpr (st + 1 < Tiles) {
                    const int next_row = (wave_tokens == Page)
                        ? ((st + 1) * 16) : ((base_row + (st + 1) * 16) & (Page - 1));
                    load_mls_tile(page_data + next_row * 128, scratch);
                }
                const bool mine = ((lane >> 2) & 3) == st;
                const float v0 = score_fp8_mls_single_scatter<head_tiles, st>(q[0], k, weights[0], odd, hi2);
                if constexpr (st == 0) { res0 = v0; } else if (mine) { res0 = v0; }
                const float v1 = score_fp8_mls_single_scatter<head_tiles, st>(q[1], k, weights[1], odd, hi2);
                if constexpr (st == 0) { res1 = v1; } else if (mine) { res1 = v1; }
                const float v2 = score_fp8_mls_single_scatter<head_tiles, st>(q[2], k, weights[2], odd, hi2);
                if constexpr (st == 0) { res2 = v2; } else if (mine) { res2 = v2; }
                if constexpr (st + 1 < Tiles) {
                    PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
                }
            });
            const int q4 = (lane >> 2) & 3;
            if (Tiles == 4 || q4 < Tiles) {
                const int tok_idx = (q4 << 4) | ((lane >> 4) << 2) | (lane & 3);
                w_res0[tok_idx] = res0;
                w_res1[tok_idx] = res1;
                w_res2[tok_idx] = res2;
            }
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
            if (Tiles == 4 || lane < wave_tokens) {
                const int n = wave_first + lane;
                if (n < ends[0]) out0[n] = w_res0[lane] * scale;
                if (n < ends[1]) out0[a.logits_stride + n] = w_res1[lane] * scale;
                if (n < ends[2]) out0[2 * a.logits_stride + n] = w_res2[lane] * scale;
            }
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
        } else {
            // Cold divergent-page fallback: keep code compact (non-unrolled st) to stay <= 105 VGPR (7 CTAs/CU).
            const int pps[3] = {p0, p1, p2};
            const bool active_out = (lane & 15) < 4;
            const int local_tok = ((lane >> 4) << 2) | (lane & 3);
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                if (pps[i] < 0) continue;
                const uint8_t* p = a.kv + int64_t(pps[i]) * a.kv_stride;
                const float* sf = reinterpret_cast<const float*>(p + Page * 128);
                #pragma nounroll
                for (int st = 0; st < Tiles; ++st) {
                    const int row_base_st = (base_row + st * 16) & (Page - 1);
                    load_mls_tile(p + row_base_st * 128, scratch);
                    PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
                    f8x16_t k[2];
                    k[0] = read_mls_tile(scratch);
                    k[1] = read_mls_tile(scratch + 1024);
                    PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
                    const float v = score_fp8_mls_single_scatter<head_tiles, 0>(q[i], k, weights[i], odd, hi2);
                    const int n = wave_first + st * 16 + local_tok;
                    if (active_out && n < ends[i]) {
                        out0[int64_t(i) * a.logits_stride + n] = v * sf[row_base_st + local_tok];
                    }
                }
            }
        }
    }
    __syncthreads();
}

#undef PAGED_MQA_MLS_WAIT
#endif

template <int Heads, int Tiles, bool SingleQuery>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8(PagedMqaFp8PackedArgs a) {
#if defined(__gfx938__)
    if constexpr (SingleQuery) {
        PagedMqaWorkRange work(a.context.data, a.width, 64 * Tiles, a.batch_size);
        int batch, first, last;
        while (work.next(batch, first, last)) {
            score_mls<Heads, Tiles, true>(a, batch, first, last, 0);
            __syncthreads();
        }
    } else {
        const int query = blockIdx.x & ((1 << a.query_shift) - 1);
        score_mls<Heads, Tiles, false>(a, blockIdx.y, blockIdx.x >> a.query_shift, 0, query);
    }
#endif
}

template <int Heads, int Page, int Tiles>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8_mls_group_kernel(PagedMqaFp8GroupArgs a) {
#if defined(__gfx938__)
    constexpr int cta_tokens = 4 * Tiles * 16;
    bool batch_shared = (a.batch_size >= 3);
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
    if (batch_shared) {
        PagedMqaGroupWorkRange<3> work(a.context.data, a.context.width, cta_tokens, a.batch_size);
        int grp, first, last;
        while (work.next(grp, first, last)) {
            score_shared_group3_8k_coalesced<Heads, Page, Tiles>(a, grp * 3, first, last);
        }
    } else {
        PagedMqaWorkRange work(a.context.data, a.context.width, cta_tokens, a.batch_size);
        int row, first, last;
        while (work.next(row, first, last)) {
            score_single_row_8k_coalesced<Heads, Page, Tiles>(a, row, first, last);
        }
    }
#endif
}

#define INSTANTIATE_PAGED_MQA_MLS(Heads, Tiles)                                              \
    template __global__ void paged_mqa_logits_fp8<Heads, Tiles, true>(PagedMqaFp8PackedArgs); \
    template __global__ void paged_mqa_logits_fp8<Heads, Tiles, false>(PagedMqaFp8PackedArgs);

INSTANTIATE_PAGED_MQA_MLS(32, 1)
INSTANTIATE_PAGED_MQA_MLS(32, 2)
INSTANTIATE_PAGED_MQA_MLS(32, 4)
INSTANTIATE_PAGED_MQA_MLS(64, 1)
INSTANTIATE_PAGED_MQA_MLS(64, 2)
INSTANTIATE_PAGED_MQA_MLS(64, 4)

#define INSTANTIATE_PAGED_MQA_MLS_GROUP(Heads)                                                           \
    template __global__ void paged_mqa_logits_fp8_mls_group_kernel<Heads, 32, 2>(PagedMqaFp8GroupArgs);  \
    template __global__ void paged_mqa_logits_fp8_mls_group_kernel<Heads, 64, 2>(PagedMqaFp8GroupArgs);  \
    template __global__ void paged_mqa_logits_fp8_mls_group_kernel<Heads, 64, 4>(PagedMqaFp8GroupArgs);

INSTANTIATE_PAGED_MQA_MLS_GROUP(8)
INSTANTIATE_PAGED_MQA_MLS_GROUP(16)
INSTANTIATE_PAGED_MQA_MLS_GROUP(32)

#undef INSTANTIATE_PAGED_MQA_MLS_GROUP
#undef INSTANTIATE_PAGED_MQA_MLS

} // namespace deepgemm
