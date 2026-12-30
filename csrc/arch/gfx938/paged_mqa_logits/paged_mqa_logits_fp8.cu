// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include "paged_mqa_logits_mls.hpp"
#include <algorithm>
#include <type_traits>

namespace deepgemm {

namespace {

constexpr int kFp8TokensPerCta = kPagedMqaWarps * kPagedMqaTokensPerWave;
constexpr int kFp8Threads = kPagedMqaWarps * WARP_SIZE_GPU;
constexpr int kFp8KvTileBytes = kPagedMqaWarps * 16 * 128;
// Regular pages add result scratch. Subpages use a two-stage KV pipe.
constexpr int kFp8PageLds = kFp8KvTileBytes + kFp8TokensPerCta * sizeof(float);
constexpr int kFp8SubpageLds = 2 * kFp8KvTileBytes;

} // namespace

torch::Tensor launch_paged_mqa_logits_fp8_gfx938(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    const std::optional<torch::Tensor>& out) {
    const int batch_size = q.size(0), next_n = q.size(1), heads = q.size(2);
    const int page_size = cache.size(1);
    const bool subpages = page_size < 16;
    const bool packed = paged_mqa_logits_has_packed_fp8_pages(q, cache, block_table);
    TORCH_CHECK(packed || next_n == 1 || next_n == 2,
                "paged_mqa_logits: unsupported dtype, shape or tensor layout");
    if (packed)
        check_paged_mqa_logits_fp8_packed_layout(q, cache, block_table);

    const int64_t width = (packed || out) ? max_model_len :
        align<int64_t>(max_model_len, subpages ? kFp8TokensPerCta : page_size);
    auto logits = out ? *out :
        torch::empty({int64_t(batch_size) * next_n, width}, q.options().dtype(torch::kFloat));
    if (!packed && !out)
        logits = logits.slice(-1, 0, max_model_len);

    const auto* q_bytes = static_cast<const uint8_t*>(q.data_ptr());
    const auto* kv_bytes = cache.data_ptr<uint8_t>();
    const auto* weight_data = weights.data_ptr<float>();
    const auto lengths = paged_mqa_context(context_lens, max_model_len);
    const auto* table = block_table.data_ptr<int>();
    auto* output = logits.data_ptr<float>();
    // PyTorch allows arbitrary row strides on a contiguous single-row view.
    const uint64_t logits_stride = out ? max_model_len : logits.stride(0);

    const auto table_width = block_table.size(1);
    const int64_t launch_tokens = std::min<int64_t>(max_model_len, table_width * page_size);
    const bool single_query = next_n == 1;
    const bool persistent = single_query && !subpages;
    const int lds = subpages ? kFp8SubpageLds : kFp8PageLds;
    const auto stream = at::hip::getCurrentHIPStream();
    const auto launch = [&](auto kernel, int tokens_per_cta, int kernel_lds, auto... args) {
        dim3 grid(ceil_div(launch_tokens, int64_t{tokens_per_cta}) * next_n, batch_size);
        if (persistent) {
            grid = paged_mqa_persistent_grid(
                grid, PagedMqaCtaKind::dense_fp8, q.get_device(), heads,
                kernel_lds <= kFp8KvTileBytes ? 1 : 0);
        }
        hipLaunchKernelGGL(kernel, grid, dim3(kFp8Threads), kernel_lds, stream, args...);
    };

    const bool aligned = paged_mqa_logits_fp8_aligned(q, cache) &&
                         (cache.stride(0) % 4 == 0) &&
                         (table_width <= INT_MAX);
    const int page_shift = page_size == 64 ? 6 : (page_size == 32 ? 5 : (page_size == 16 ? 4 : 0));

    DISPATCH_NUM_HEADS(heads, NUM_HEADS, [&] {
        if constexpr (NUM_HEADS <= 32) {
            const int64_t elements = int64_t(batch_size) * launch_tokens;
            if (single_query && page_size >= 32 && aligned && (!packed || elements > 16384)) {
                const PagedMqaFp8GroupArgs gargs{
                    q_bytes, kv_bytes, weight_data, lengths, table, output,
                    int64_t(cache.stride(0)), int64_t(block_table.stride(0)), int64_t(logits_stride),
                    batch_size, page_size, page_shift, static_cast<int>(table_width),
                };
                if (page_size == 64) {
                    if (elements <= 32768) {
                        const dim3 full(unsigned(ceil_div(launch_tokens, int64_t{128})), unsigned(batch_size));
                        const dim3 grid = paged_mqa_persistent_grid(
                            full, PagedMqaCtaKind::dense_fp8, q.get_device(), NUM_HEADS, 3);
                        hipLaunchKernelGGL((paged_mqa_logits_fp8_mls_group_kernel<NUM_HEADS, 64, 2>),
                                           grid, dim3(kFp8Threads), kFp8KvTileBytes, stream, gargs);
                    } else {
                        const dim3 full(unsigned(ceil_div(launch_tokens, int64_t{256})), unsigned(batch_size));
                        const dim3 grid = paged_mqa_persistent_grid(
                            full, PagedMqaCtaKind::dense_fp8, q.get_device(), NUM_HEADS, 3);
                        hipLaunchKernelGGL((paged_mqa_logits_fp8_mls_group_kernel<NUM_HEADS, 64, 4>),
                                           grid, dim3(kFp8Threads), kFp8KvTileBytes, stream, gargs);
                    }
                } else {
                    const dim3 full(unsigned(ceil_div(launch_tokens, int64_t{128})), unsigned(batch_size));
                    const dim3 grid = paged_mqa_persistent_grid(
                        full, PagedMqaCtaKind::dense_fp8, q.get_device(), NUM_HEADS, 3);
                    hipLaunchKernelGGL((paged_mqa_logits_fp8_mls_group_kernel<NUM_HEADS, 32, 2>),
                                       grid, dim3(kFp8Threads), kFp8KvTileBytes, stream, gargs);
                }
                return;
            }
        }
        if constexpr (NUM_HEADS == 32 || NUM_HEADS == 64) {
            if (packed) {
                const PagedMqaFp8PackedArgs args{
                    q_bytes, kv_bytes, weight_data, lengths, table, output,
                    max_model_len, static_cast<int>(table_width), batch_size, next_n / 2,
                };
                const auto launch_tiles = [&](auto tiles) {
                    constexpr int Tiles = decltype(tiles)::value;
                    const auto kernel = single_query ? paged_mqa_logits_fp8<NUM_HEADS, Tiles, true>
                                                     : paged_mqa_logits_fp8<NUM_HEADS, Tiles, false>;
                    launch(kernel, 64 * Tiles, kFp8KvTileBytes, args);
                };
                // Small grids favor less serial KV work per wave; large grids reuse Q.
                const int64_t elements = int64_t(batch_size) * next_n * max_model_len;
                if (elements <= 16384) {
                    launch_tiles(std::integral_constant<int, 1>{});
                } else if (elements <= 32768) {
                    launch_tiles(std::integral_constant<int, 2>{});
                } else {
                    launch_tiles(std::integral_constant<int, 4>{});
                }
                return;
            }
        }
        using Element = at::Float8_e4m3fn;
        const auto* scales = reinterpret_cast<const float*>(kv_bytes + page_size * q.size(3));
        const int num_pages = cache.size(0);
        DISPATCH_BLOCK_KV(page_size, BLOCK_KV, [&] {
            DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                launch(paged_mqa_logits_fp8<Element, NEXT_N, NUM_HEADS, BLOCK_KV>, kFp8TokensPerCta, lds,
                       reinterpret_cast<const Element*>(q_bytes), reinterpret_cast<const Element*>(kv_bytes),
                       scales, weight_data, batch_size, num_pages, uint64_t(cache.stride(0)),
                       logits_stride, uint64_t(block_table.stride(0)), lengths, output, table);
            });
        });
    });
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(error));
    return logits;
}

namespace {

#define PAGED_MQA_FP8_WAIT(instruction)             \
    do {                                            \
        __builtin_amdgcn_sched_barrier(0);            \
        asm volatile(instruction ::: "memory");     \
        __builtin_amdgcn_sched_barrier(0);            \
    } while (false)

template <bool Aligned>
struct PagedMqaFp8 {
    using Fragment = f8x16_t;
    using Accumulator = fp32x4;
    static constexpr int Step = 64, QBytes = 1, KBytes = 1;
    static constexpr auto CtaKind = PagedMqaCtaKind::tiled_fp8;
    static constexpr bool Scaled = true, StageSubpages = Aligned, StageHighHeads = false;
    static constexpr bool AlignedOperands = Aligned;

    static __device__ __forceinline__ Fragment load_q(const uint8_t* row, int step, int group) {
        return paged_mqa_load<Fragment, Aligned>(row + step * 64 + group * 16);
    }

    static __device__ __forceinline__ Fragment load_k(const uint8_t* row, int step, int group) {
        return load_q(row, step, group);
    }

    static __device__ __forceinline__ void mma(Fragment k, Fragment q, Accumulator& c) {
        builtin_fp8_mmac(k.front, q.front, c);
        builtin_fp8_mmac(k.rear, q.rear, c);
    }

    static __device__ __forceinline__ void load_subpages(
        const PagedMqaWorkArgs& a, int physical_page, int, Fragment (&k)[2]) {
        extern __shared__ __align__(1024) uint8_t lds[];
        const int lane = threadIdx.x & 63;
        auto* tile = lds + (threadIdx.x >> 6) * 2048;
        const int subpages = 16 / a.page;
        for (int s = 0; s < subpages; ++s) {
            const int page = __shfl(physical_page, s * a.page, 64);
            if (page < 0) {
                continue;
            }
            const auto* payload = a.kv + int64_t(page) * a.kv_stride;
            alignas(16) long desc[2];
            desc[0] = reinterpret_cast<uintptr_t>(payload);
            desc[1] = (long(0x20000) << 32) | 0xfffffffe;
            auto* destination = tile + s * a.page * 128;
            if (a.page == 4) {
                buffer_load_lds_x2(reinterpret_cast<v4i*>(desc), destination, lane * 8);
            } else {
                buffer_load_lds_x4(reinterpret_cast<v4i*>(desc), destination, lane * 16);
            }
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
        const auto* token = tile + (lane & 15) * 128 + (lane >> 4) * 16;
        k[0] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token) : Fragment{};
        k[1] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token + 64) : Fragment{};
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
    }
};

// Native multi-query (next_n >= 2) page_size == 64 fast path:
// Strictly 8 KiB LDS (chunked Q load + wave-private scratch reuse for 64-lane 256B coalesced stores),
// full 4-wave x 64-token/wave main loop + 4-wave-split 16-token/wave tail loop (eliminates wave idle
// on short 4K sequences where each CTA owns 1..3 pages), and scale preloaded before vmcnt(0).
template <int Heads, int Rows>
__device__ __forceinline__ void paged_mqa_mls_score_span_page64(
    const PagedMqaWorkArgs& a, int request, int query, int first, int last) {
    constexpr int head_tiles = (Heads + 15) / 16;
    const int lane = threadIdx.x & 63;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const int row_base = request * a.next_n + query;
    int ends[Rows], max_end = 0;
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        ends[row] = a.context.limit(request, query + row, a.next_n);
        max_end = ::max(max_end, ends[row]);
    }
    last = ::min(last, int((int64_t(max_end) + 63) / 64));
    if (first >= last) {
        return;
    }

    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[Rows][head_tiles][2];
    float weights[Rows][head_tiles];
    load_q_rows_8k_lds<Heads, Rows>(a.q, a.weights, row_base, a.batch * a.next_n, lds, q, weights);

    const int* table = a.table + int64_t(request) * a.table_stride;
    uint8_t* scratch = lds + wave * 2048;
    float* w_res = reinterpret_cast<float*>(scratch);

    int tile = first;
    for (; tile + 4 <= last; tile += 4) {
        const int t_idx = tile + wave;
        const int wave_first = t_idx * 64;
        const int pp = (wave_first < max_end && t_idx < a.table_cols)
            ? __builtin_amdgcn_readfirstlane(table[t_idx]) : -1;
        if (pp < 0) continue;

        const uint8_t* page_data = a.kv + int64_t(pp) * a.kv_stride;
        const float scale = reinterpret_cast<const float*>(page_data + 64 * 128)[lane];
        matrix_load_128x16_b8_t(scratch, make_mls_128x16_b8_srsrc(page_data, 128, 0));
        PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");

        float res[Rows];
        paged_mqa_static_for<0, 4>([&](auto st_c) {
            constexpr int st = decltype(st_c)::value;
            f8x16_t k[2];
            *reinterpret_cast<v4i*>(&k[0]) = ds_read_matrix_trans_b8(scratch);
            *reinterpret_cast<v4i*>(&k[1]) = ds_read_matrix_trans_b8(scratch + 1024);
            PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
            if constexpr (st + 1 < 4) {
                matrix_load_128x16_b8_t(
                    scratch, make_mls_128x16_b8_srsrc(page_data + (st + 1) * 16 * 128, 128, 0));
            }
            const bool mine = ((lane >> 2) & 3) == st;
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const float v = score_fp8_mls_single_scatter<head_tiles, st>(q[row], k, weights[row], odd, hi2);
                if constexpr (st == 0) {
                    res[row] = v;
                } else if (mine) {
                    res[row] = v;
                }
            }
            if constexpr (st + 1 < 4) {
                PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
            }
        });

        const int tok_idx = ((lane & 12) << 2) | ((lane >> 4) << 2) | (lane & 3);
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            w_res[row * 64 + tok_idx] = res[row];
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
        const int n = wave_first + lane;
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            if (n < ends[row]) {
                a.logits[int64_t(row_base + row) * a.context.width + n] = w_res[row * 64 + lane] * scale;
            }
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
    }

    // 4-wave split tail (1..3 remaining pages): all 4 waves process 16 tokens each of the same page,
    // immediately prefetching tile+1 into scratch after ds_read (direct 16-lane store avoids w_res LDS
    // conflict with next-tile prefetch).
    if (tile < last) {
        const bool active_out = (lane & 15) < 4;
        const int local_tok = ((lane >> 4) << 2) | (lane & 3);
        const auto prime_tail = [&](int t_idx, float& out_scale) -> const uint8_t* {
            const int wf = t_idx * 64 + wave * 16;
            const int pp = (wf < max_end && t_idx < a.table_cols)
                ? __builtin_amdgcn_readfirstlane(table[t_idx]) : -1;
            if (pp < 0) return nullptr;
            const uint8_t* pd = a.kv + int64_t(pp) * a.kv_stride;
            if (active_out) {
                out_scale = reinterpret_cast<const float*>(pd + 64 * 128)[wave * 16 + local_tok];
            }
            matrix_load_128x16_b8_t(scratch, make_mls_128x16_b8_srsrc(pd + wave * 16 * 128, 128, 0));
            return pd;
        };
        float scale = 0.f;
        const uint8_t* pd = prime_tail(tile, scale);
        for (; tile < last; ++tile) {
            PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
            f8x16_t k[2];
            if (pd) {
                *reinterpret_cast<v4i*>(&k[0]) = ds_read_matrix_trans_b8(scratch);
                *reinterpret_cast<v4i*>(&k[1]) = ds_read_matrix_trans_b8(scratch + 1024);
            }
            PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
            float next_scale = 0.f;
            const uint8_t* next_pd = (tile + 1 < last) ? prime_tail(tile + 1, next_scale) : nullptr;
            if (pd) {
                const int n = tile * 64 + wave * 16 + local_tok;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    const float v = score_fp8_mls_single_scatter<head_tiles, 0>(q[row], k, weights[row], odd, hi2);
                    if (active_out && n < ends[row]) {
                        a.logits[int64_t(row_base + row) * a.context.width + n] = v * scale;
                    }
                }
            }
            pd = next_pd;
            scale = next_scale;
        }
    }
    __syncthreads();
}

template <int Heads, int Rows>
__device__ __forceinline__ void paged_mqa_mls_score_span(
    const PagedMqaWorkArgs& a, int request, int query, int first, int last) {
    constexpr int head_tiles = (Heads + 15) / 16, q_tile_bytes = 16 * 128;
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int row_base = request * a.next_n + query;
    int ends[Rows], max_end = 0;
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        ends[row] = a.context.limit(request, query + row, a.next_n);
        max_end = ::max(max_end, ends[row]);
    }
    last = ::min(last, int((int64_t(max_end) + 63) / 64));
    if (first >= last) {
        return;
    }

    extern __shared__ __align__(1024) uint8_t lds[];
    f8x16_t q[Rows][head_tiles][2];
    float weights[Rows][head_tiles];
    load_q_rows_8k_lds<Heads, Rows>(a.q, a.weights, row_base, a.batch * a.next_n, lds, q, weights);

    const bool odd = (lane & 1) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool active_out = (lane & 15) < 4;
    const int local_tok = ((lane >> 4) << 2) | (lane & 3);
    const int* table = a.table + int64_t(request) * a.table_stride;
    auto* scratch = lds + wave * q_tile_bytes;
    const auto load_tile = [&](int index, float& out_scale) {
        const int logical_page = index >> a.page_shift;
        const int physical_page = index < max_end && logical_page < a.table_cols
            ? __builtin_amdgcn_readfirstlane(table[logical_page]) : -1;
        const auto* page = physical_page >= 0 ? a.kv + int64_t(physical_page) * a.kv_stride : nullptr;
        if (page) {
            const auto* payload = page + (index & (a.page - 1)) * 128;
            matrix_load_128x16_b8_t(scratch, make_mls_128x16_b8_srsrc(payload, 128, 0));
            if (active_out) {
                const auto* sf = reinterpret_cast<const float*>(page + a.page * 128);
                out_scale = sf[(index + local_tok) & (a.page - 1)];
            }
        }
        return page;
    };
    float scale = 0.f;
    const auto* page = load_tile(first * 64 + wave * 16, scale);
    for (int tile = first; tile < last; ++tile) {
        const int token = tile * 64 + wave * 16;
        const int column = token + local_tok;
        PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
        f8x16_t k[2];
        if (page) {
            k[0] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(scratch));
            k[1] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(scratch + 1024));
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
        float next_scale = 0.f;
        const auto* next_page = tile + 1 < last ? load_tile(token + 64, next_scale) : nullptr;
        if (page) {
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                if (token >= ends[row]) {
                    continue;
                }
                const float v = score_fp8_mls_single_scatter<head_tiles, 0>(q[row], k, weights[row], odd, hi2);
                if (active_out && column < ends[row]) {
                    a.logits[int64_t(row_base + row) * a.context.width + column] = v * scale;
                }
            }
        }
        page = next_page;
        scale = next_scale;
    }
    __syncthreads();
}

// Device-side page64 work range: keeps the same 64-token schedule_meta contract as
// PagedMqaQueryRange<Inline, 64, Queries>, while dynamically capping active CTAs to total / 4
// when total >= 256 pages so medium/short sequences (e.g. 4K B=16 = 1024 pages on 448-CTA grid)
// assign >= 4 pages per active CTA and stay on the full 4-wave 256-token coalesced main loop.
template <bool Inline, int Queries>
class PagedMqaPage64Range {
    const int64_t* prefix_;
    uint64_t cursor_ = 0, end_ = 0, base_ = 0;
    uint64_t lane_tiles_ = 0;
    int unit_ = 0;

public:
    __device__ __forceinline__ PagedMqaPage64Range(
        const PagedMqaWorkArgs& a, int units, int groups, unsigned worker, unsigned workers)
        : prefix_(a.prefix) {
        if constexpr (!Inline) {
            if constexpr (Queries == 4) {
                prefix_ += 2 * (a.batch * ((a.next_n + 1) / 2) + 1);
            }
            prefix_ += units + 1;
        }
        uint64_t total, inclusive = 0;
        if constexpr (Inline) {
            const int lane = threadIdx.x & 63;
            if (lane < units) {
                const int request = groups == 1 ? lane : lane / groups;
                const int first = (lane - request * groups) * Queries;
                int length = 0;
                #pragma unroll
                for (int row = 0; row < Queries; ++row) {
                    if (first + row < a.next_n) {
                        length = ::max(length, a.context.limit(request, first + row, a.next_n));
                    }
                }
                lane_tiles_ = (uint64_t(length) + 63) / 64;
            }
            inclusive = lane_tiles_;
            for (int offset = 1; offset < 64; offset <<= 1) {
                const uint64_t left = __shfl_up(inclusive, offset, 64);
                if (lane >= offset) {
                    inclusive += left;
                }
            }
            total = __shfl(inclusive, 63, 64);
        } else {
            total = prefix_[units];
        }
        const uint64_t cap = total >= 256u ? (total / 4) : (total > 0 ? total : 1u);
        const unsigned active_workers = cap < uint64_t(workers) ? unsigned(cap) : workers;
        if (worker >= active_workers) {
            return;
        }
        const uint64_t quotient = total <= UINT32_MAX ? uint32_t(total) / active_workers : total / active_workers;
        const uint64_t remainder = total - quotient * active_workers;
        cursor_ = worker * quotient + ::min(uint64_t(worker), remainder);
        end_ = cursor_ + quotient + (worker < remainder);
        if (cursor_ >= end_) {
            return;
        }
        if constexpr (Inline) {
            unit_ = __ffsll(__ballot(inclusive > cursor_)) - 1;
            base_ = __shfl(inclusive - lane_tiles_, unit_, 64);
        } else {
            int hi = units;
            while (unit_ < hi) {
                const int middle = unit_ + (hi - unit_) / 2;
                if (uint64_t(prefix_[middle + 1]) <= cursor_) {
                    unit_ = middle + 1;
                } else {
                    hi = middle;
                }
            }
            base_ = prefix_[unit_];
        }
    }

    __device__ __forceinline__ bool next(int& unit, int& first, int& last) {
        while (cursor_ < end_) {
            const uint64_t boundary = Inline ? base_ + __shfl(lane_tiles_, unit_, 64) : prefix_[unit_ + 1];
            const uint64_t stop = ::min(boundary, end_);
            unit = unit_++;
            first = int(cursor_ - base_);
            last = int(stop - base_);
            cursor_ = stop;
            base_ = boundary;
            if (first < last) {
                return true;
            }
        }
        return false;
    }
};

template <int Heads, bool Inline, int Queries, bool Page64>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8_mls_kv_reuse_kernel(PagedMqaWorkArgs a) {
    const int groups = (a.next_n + Queries - 1) / Queries, units = a.batch * groups;
    using WorkRange = std::conditional_t<
        Page64, PagedMqaPage64Range<Inline, Queries>, PagedMqaQueryRange<Inline, 64, Queries>>;
    WorkRange range(a, units, groups, blockIdx.x, gridDim.x);
    int unit, first, last;
    while (range.next(unit, first, last)) {
        const int request = groups == 1 ? unit : unit / groups;
        const int query = (unit - request * groups) * Queries;
        const auto run_span = [&]<int Rows>() {
            if constexpr (Page64) {
                paged_mqa_mls_score_span_page64<Heads, Rows>(a, request, query, first, last);
            } else {
                paged_mqa_mls_score_span<Heads, Rows>(a, request, query, first, last);
            }
        };
        if constexpr (Queries == 4) {
            if (query + 3 < a.next_n) {
                run_span.template operator()<4>();
                continue;
            }
            if (query + 2 < a.next_n) {
                run_span.template operator()<3>();
                continue;
            }
        }
        if (query + 1 < a.next_n) {
            run_span.template operator()<2>();
        } else {
            run_span.template operator()<1>();
        }
    }
}

} // namespace

#undef PAGED_MQA_FP8_WAIT

void launch_paged_mqa_logits_fp8_scheduled(PagedMqaWorkArgs args, int heads, int device, hipStream_t stream) {
    const bool aligned = paged_mqa_operands_aligned(args);
    DISPATCH_NUM_HEADS(heads, Heads, [&] {
        if (args.page >= 16 && aligned) {
            const int64_t upper = std::min<int64_t>(args.context.width, int64_t(args.table_cols) * args.page);
            const bool page64 = (args.page == 64);
            const auto launch = [&]<int Queries>() {
                const dim3 full(unsigned((upper + 63) / 64),
                                unsigned(args.batch * ((args.next_n + Queries - 1) / Queries)));
                constexpr int lds = 8192;
                const dim3 grid = paged_mqa_persistent_grid(
                    full, PagedMqaCtaKind::tiled_fp8_mls, device, Heads, Queries);
                if (page64) {
                    const auto kernel = args.prefix ? paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, false, Queries, true>
                                                    : paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, true, Queries, true>;
                    hipLaunchKernelGGL(kernel, grid, dim3(256), lds, stream, args);
                } else {
                    const auto kernel = args.prefix ? paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, false, Queries, false>
                                                    : paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, true, Queries, false>;
                    hipLaunchKernelGGL(kernel, grid, dim3(256), lds, stream, args);
                }
            };
            if constexpr (Heads <= 32) {
                if (args.next_n > 2 && args.four_query_plan) {
                    launch.template operator()<4>();
                    return;
                }
            }
            launch.template operator()<2>();
        } else if (aligned) {
            if constexpr (Heads <= 32) {
                if (args.next_n == 1) {
                    launch_paged_mqa_pages<PagedMqaFp8<true>, Heads, 64>(args, device, stream);
                    return;
                }
            }
            launch_paged_mqa_pages<PagedMqaFp8<true>, Heads>(args, device, stream);
        } else {
            launch_paged_mqa_pages<PagedMqaFp8<false>, Heads>(args, device, stream);
        }
    });
}

} // namespace deepgemm
