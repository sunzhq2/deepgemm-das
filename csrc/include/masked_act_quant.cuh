#pragma once
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <hip/hip_runtime.h>

namespace deepgemm::masked_act_quant {

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __uint_as_float(packed << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __uint_as_float(packed & 0xffff0000u);
}

template <typename Output, int QMax>
__device__ __forceinline__ uint32_t quantize_pack4(
    float x0, float x1, float x2, float x3, float scale) {
    const float q0 = fminf(float(QMax), fmaxf(-float(QMax), x0 / scale));
    const float q1 = fminf(float(QMax), fmaxf(-float(QMax), x1 / scale));
    const float q2 = fminf(float(QMax), fmaxf(-float(QMax), x2 / scale));
    const float q3 = fminf(float(QMax), fmaxf(-float(QMax), x3 / scale));
    if constexpr (QMax == 127) {
        return uint32_t(uint8_t(int8_t(nearbyintf(q0)))) |
               (uint32_t(uint8_t(int8_t(nearbyintf(q1)))) << 8) |
               (uint32_t(uint8_t(int8_t(nearbyintf(q2)))) << 16) |
               (uint32_t(uint8_t(int8_t(nearbyintf(q3)))) << 24);
    } else {
#if defined(__gfx938__) || defined(__gfx946__)
        uint32_t packed = 0;
        packed = __builtin_hcu_cvt_pk_fp8_f32(q0, q1, packed, false);
        packed = __builtin_hcu_cvt_pk_fp8_f32(q2, q3, packed, true);
        return packed;
#else
        return uint32_t(Output(q0).x) |
               (uint32_t(Output(q1).x) << 8) |
               (uint32_t(Output(q2).x) << 16) |
               (uint32_t(Output(q3).x) << 24);
#endif
    }
}

// Generic scalar fallback (unaligned pointers or Columns % 8 != 0).
// Capped at <= 16 BF16 elements (8 VGPRs) in registers so it never spills VGPRs to scratch.
template <typename Output, int QMax, int ValuesPerThread>
__global__ void quantize(const c10::BFloat16* __restrict__ input, Output* __restrict__ output,
                         float* __restrict__ scales, const int32_t* __restrict__ masked_m,
                         int64_t rows, int64_t columns) {
    const int64_t row = blockIdx.x;
    if (row % rows >= masked_m[row / rows]) return;
    const uint16_t* row_in = reinterpret_cast<const uint16_t*>(input + row * columns);
    Output* row_out = output + row * columns;

    uint16_t cached[ValuesPerThread];
    float maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; ++i) {
        const int64_t column = threadIdx.x + i * 256;
        const uint16_t bits = column < columns ? row_in[column] : 0u;
        cached[i] = bits;
        maximum = fmaxf(maximum, fabsf(__uint_as_float(uint32_t(bits) << 16)));
    }
    if constexpr (ValuesPerThread == 16) {
        for (int64_t column = threadIdx.x + 16 * 256; column < columns; column += 256)
            maximum = fmaxf(maximum, fabsf(__uint_as_float(uint32_t(row_in[column]) << 16)));
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    __shared__ float wave_maxima[4];
    if ((threadIdx.x & 63) == 0) wave_maxima[threadIdx.x / 64] = maximum;
    __syncthreads();
    maximum = fmaxf(fmaxf(wave_maxima[0], wave_maxima[1]),
                    fmaxf(wave_maxima[2], wave_maxima[3]));
    const float scale = fmaxf(maximum, 1.0e-4f) * (1.0f / QMax);
    if (threadIdx.x == 0) scales[row] = scale;
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; ++i) {
        const int64_t column = threadIdx.x + i * 256;
        if (column < columns) {
            const float val = __uint_as_float(uint32_t(cached[i]) << 16);
            const float normalized = fminf(float(QMax), fmaxf(-float(QMax), val / scale));
            if constexpr (QMax == 127)
                row_out[column] = static_cast<Output>(nearbyintf(normalized));
            else
                row_out[column] = Output(normalized);
        }
    }
    if constexpr (ValuesPerThread == 16) {
        for (int64_t column = threadIdx.x + 16 * 256; column < columns; column += 256) {
            const float val = __uint_as_float(uint32_t(row_in[column]) << 16);
            const float normalized = fminf(float(QMax), fmaxf(-float(QMax), val / scale));
            if constexpr (QMax == 127)
                row_out[column] = static_cast<Output>(nearbyintf(normalized));
            else
                row_out[column] = Output(normalized);
        }
    }
}

// Vectorized 128-bit load (BF16x8) + 64-bit store (FP8/INT8x8) kernel for ANY columns % 8 == 0.
// Caches raw packed BF16 in uint4 (4 VGPRs per 8 elements vs 8 VGPRs for float[8]), halving VGPR
// pressure and achieving 0 VGPR spills and high wave occupancy across all real MoE widths
// (1536, 2048, 2304, 3072, 4096, 5120, 6144, 7168, 8192, ...).
// When Exact == true, total_packs == MaxPacks * ThreadsPerRow (zero bounds checks).
// When Exact == false and Tight == true, packs 0..MaxPacks-2 are guaranteed in-bounds and only
// the final pack checks (p < total_packs).
template <typename Output, int QMax, int MaxPacks, int ThreadsPerRow,
          bool Exact = false, bool TwoPass = false, bool Tight = true>
__global__ __launch_bounds__(256) void quantize_wave(
    const c10::BFloat16* __restrict__ input,
    Output* __restrict__ output, float* __restrict__ scales,
    const int32_t* __restrict__ masked_m,
    uint32_t rows, uint32_t total_rows, int rows_log2, uint32_t columns) {
    const uint32_t row = uint32_t(blockIdx.x) * (256 / ThreadsPerRow) + threadIdx.x / ThreadsPerRow;
    if (row >= total_rows) return;
    const uint32_t expert = rows_log2 >= 0 ? (row >> rows_log2) : (row / rows);
    const uint32_t token = rows_log2 >= 0 ? (row & (rows - 1)) : (row % rows);
    if (int32_t(token) >= masked_m[expert]) return;

    const int lane = threadIdx.x & (ThreadsPerRow - 1);
    const uint4* row_in = reinterpret_cast<const uint4*>(input + int64_t(row) * columns);
    uint64_t* row_out = reinterpret_cast<uint64_t*>(output + int64_t(row) * columns);
    const uint32_t total_packs = columns >> 3;

    uint4 cached[MaxPacks];
    float maximum = 0.0f;

    auto update_max_u4 = [&](const uint4& v) {
        const float a0 = fabsf(bf16_lo_to_f32(v.x));
        const float a1 = fabsf(bf16_hi_to_f32(v.x));
        const float a2 = fabsf(bf16_lo_to_f32(v.y));
        const float a3 = fabsf(bf16_hi_to_f32(v.y));
        const float a4 = fabsf(bf16_lo_to_f32(v.z));
        const float a5 = fabsf(bf16_hi_to_f32(v.z));
        const float a6 = fabsf(bf16_lo_to_f32(v.w));
        const float a7 = fabsf(bf16_hi_to_f32(v.w));
        maximum = fmaxf(maximum,
                        fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                              fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))));
    };

    if constexpr (!TwoPass) {
        constexpr int FullPacks = Exact ? MaxPacks : (Tight ? (MaxPacks - 1) : 0);
        // Issue all 128-bit vector loads back-to-back to maximize memory-level parallelism.
        #pragma unroll
        for (int i = 0; i < FullPacks; ++i) {
            cached[i] = row_in[uint32_t(lane) + uint32_t(i) * ThreadsPerRow];
        }
        #pragma unroll
        for (int i = FullPacks; i < MaxPacks; ++i) {
            const uint32_t p = uint32_t(lane) + uint32_t(i) * ThreadsPerRow;
            if (p < total_packs) cached[i] = row_in[p];
        }
        #pragma unroll
        for (int i = 0; i < FullPacks; ++i) {
            update_max_u4(cached[i]);
        }
        #pragma unroll
        for (int i = FullPacks; i < MaxPacks; ++i) {
            const uint32_t p = uint32_t(lane) + uint32_t(i) * ThreadsPerRow;
            if (p < total_packs) update_max_u4(cached[i]);
        }
    } else {
        for (uint32_t p = uint32_t(lane); p < total_packs; p += ThreadsPerRow) {
            update_max_u4(row_in[p]);
        }
    }

    #pragma unroll
    for (int offset = 32; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    if constexpr (ThreadsPerRow == 256) {
        __shared__ float wave_maxima[4];
        if ((lane & 63) == 0) wave_maxima[lane >> 6] = maximum;
        __syncthreads();
        maximum = fmaxf(fmaxf(wave_maxima[0], wave_maxima[1]),
                        fmaxf(wave_maxima[2], wave_maxima[3]));
    }
    const float scale = fmaxf(maximum, 1.0e-4f) * (1.0f / QMax);
    if (!lane) scales[row] = scale;

    auto quant_store_u4 = [&](uint32_t p, const uint4& v) {
        const uint32_t lo = quantize_pack4<Output, QMax>(
            bf16_lo_to_f32(v.x), bf16_hi_to_f32(v.x),
            bf16_lo_to_f32(v.y), bf16_hi_to_f32(v.y), scale);
        const uint32_t hi = quantize_pack4<Output, QMax>(
            bf16_lo_to_f32(v.z), bf16_hi_to_f32(v.z),
            bf16_lo_to_f32(v.w), bf16_hi_to_f32(v.w), scale);
        row_out[p] = uint64_t(lo) | (uint64_t(hi) << 32);
    };

    if constexpr (!TwoPass) {
        constexpr int FullPacks = Exact ? MaxPacks : (Tight ? (MaxPacks - 1) : 0);
        #pragma unroll
        for (int i = 0; i < FullPacks; ++i) {
            quant_store_u4(uint32_t(lane) + uint32_t(i) * ThreadsPerRow, cached[i]);
        }
        #pragma unroll
        for (int i = FullPacks; i < MaxPacks; ++i) {
            const uint32_t p = uint32_t(lane) + uint32_t(i) * ThreadsPerRow;
            if (p < total_packs) quant_store_u4(p, cached[i]);
        }
    } else {
        for (uint32_t p = uint32_t(lane); p < total_packs; p += ThreadsPerRow) {
            quant_store_u4(p, row_in[p]);
        }
    }
}

template <typename Output, int QMax, int ThreadsPerRow>
inline void dispatch_wave_packs(
    const c10::BFloat16* in_ptr, Output* out_ptr, float* sc_ptr,
    const int32_t* mask_ptr, uint32_t rows, uint32_t total_rows,
    int rows_log2, uint32_t ucols, hipStream_t stream) {
    constexpr uint32_t elems_per_pack = ThreadsPerRow * 8u;
    const uint32_t total_packs = ucols >> 3;
    const uint32_t packs_per_thr = (total_packs + ThreadsPerRow - 1u) / ThreadsPerRow;
    const bool is_exact = (total_packs % ThreadsPerRow) == 0u;
    const dim3 grid(ThreadsPerRow == 256 ? total_rows : (total_rows + 3u) / 4u);
    const dim3 block(256);

    auto launch_exact_or_tail = [&](auto packs_tag) {
        constexpr int P = decltype(packs_tag)::value;
        if (is_exact) {
            hipLaunchKernelGGL((quantize_wave<Output, QMax, P, ThreadsPerRow, true, false, true>),
                grid, block, 0, stream, in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols);
        } else {
            hipLaunchKernelGGL((quantize_wave<Output, QMax, P, ThreadsPerRow, false, false, true>),
                grid, block, 0, stream, in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols);
        }
    };

    (void)elems_per_pack;
    if (packs_per_thr == 1) {
        launch_exact_or_tail(std::integral_constant<int, 1>{});
    } else if (packs_per_thr == 2) {
        launch_exact_or_tail(std::integral_constant<int, 2>{});
    } else if (packs_per_thr == 3) {
        launch_exact_or_tail(std::integral_constant<int, 3>{});
    } else if (packs_per_thr == 4) {
        launch_exact_or_tail(std::integral_constant<int, 4>{});
    } else if (packs_per_thr <= 8) {
        hipLaunchKernelGGL((quantize_wave<Output, QMax, 8, ThreadsPerRow, false, false, false>),
            grid, block, 0, stream, in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols);
    } else {
        hipLaunchKernelGGL((quantize_wave<Output, QMax, 1, ThreadsPerRow, false, true, false>),
            grid, block, 0, stream, in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols);
    }
}

template <typename Output, int QMax>
inline bool launch_wave(torch::Tensor input, torch::Tensor mask, torch::Tensor output,
                        torch::Tensor scales, hipStream_t stream) {
    const int64_t cols = input.size(2);
    if ((cols & 7) != 0) return false;
    // Contiguous views may still have an unaligned storage offset.
    if ((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15) ||
        (reinterpret_cast<uintptr_t>(output.data_ptr()) & 7)) return false;

    const uint32_t rows = static_cast<uint32_t>(input.size(1));
    const uint32_t total_rows = static_cast<uint32_t>(input.size(0) * input.size(1));
    const int rows_log2 = (rows & (rows - 1)) == 0 ? __builtin_ctz(rows) : -1;
    const uint32_t ucols = static_cast<uint32_t>(cols);
    const auto* in_ptr = input.data_ptr<c10::BFloat16>();
    auto* out_ptr = output.data_ptr<Output>();
    auto* sc_ptr = scales.data_ptr<float>();
    const auto* mask_ptr = mask.data_ptr<int32_t>();

    // Use 4 waves/row (256 threads/row) for wide rows (>=1536, >=75% thread utilization,
    // cutting per-thread FP32 divisions and VGPRs by 4x) or small grids (total_rows <= 128).
    const bool use_256 = (cols >= 1536) || (cols >= 1024 && total_rows <= 128);
    if (use_256) {
        dispatch_wave_packs<Output, QMax, 256>(
            in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols, stream);
    } else {
        dispatch_wave_packs<Output, QMax, 64>(
            in_ptr, out_ptr, sc_ptr, mask_ptr, rows, total_rows, rows_log2, ucols, stream);
    }
    return true;
}

inline void validate(torch::Tensor input, torch::Tensor mask,
                     torch::Tensor output, torch::Tensor scales, bool int8) {
    TORCH_CHECK(input.is_cuda() && output.is_cuda() && scales.is_cuda() && mask.is_cuda(),
                "quant tensors must be on GPU");
    TORCH_CHECK(input.device() == output.device() && input.device() == scales.device()
                && input.device() == mask.device(), "quant tensors must share a device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && scales.is_contiguous()
                && mask.is_contiguous(), "quant tensors must be contiguous");
    TORCH_CHECK(input.dim() == 3 && input.scalar_type() == at::kBFloat16,
                "workspace must be BF16 [E,M,N]");
    TORCH_CHECK(input.size(2) > 0 && input.size(1) > 0, "M and N must be positive");
    TORCH_CHECK(output.sizes() == input.sizes(), "quant output must match workspace shape");
    TORCH_CHECK(output.scalar_type() == (int8 ? at::kChar : at::kFloat8_e4m3fn),
                "incorrect quant output dtype");
    TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.dim() == 3 &&
                scales.size(0) == input.size(0) && scales.size(1) == input.size(1) &&
                scales.size(2) == 1,
                "output scales must be FP32 [E,M,1] (per-token)");
    TORCH_CHECK(mask.scalar_type() == at::kInt && mask.numel() == input.size(0),
                "masked_m must have E int32 elements");
    const int64_t blocks = input.size(0) * input.size(1);
    TORCH_CHECK(blocks <= 2147483647LL, "quant grid is too large");
}

template <typename Output, int QMax, int ValuesPerThread = 1>
inline void launch_typed(torch::Tensor input, torch::Tensor mask,
                         torch::Tensor output, torch::Tensor scales, hipStream_t stream) {
    if (input.size(2) > ValuesPerThread * 256) {
        if constexpr (ValuesPerThread < 16) {
            launch_typed<Output, QMax, ValuesPerThread * 2>(input, mask, output, scales, stream);
            return;
        }
    }
    hipLaunchKernelGGL((quantize<Output, QMax, ValuesPerThread>),
        dim3(input.size(0) * input.size(1)), dim3(256), 0, stream,
        input.data_ptr<c10::BFloat16>(), output.data_ptr<Output>(),
        scales.data_ptr<float>(), mask.data_ptr<int32_t>(), input.size(1), input.size(2));
}

inline void launch(torch::Tensor input, torch::Tensor mask,
                   torch::Tensor output, torch::Tensor scales, bool int8) {
    const c10::DeviceGuard guard(input.device());
    if (!input.size(0) || !input.size(1)) return;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    if (int8) {
        if (!launch_wave<int8_t, 127>(input, mask, output, scales, stream))
            launch_typed<int8_t, 127>(input, mask, output, scales, stream);
    } else {
        if (!launch_wave<c10::Float8_e4m3fn, 448>(input, mask, output, scales, stream))
            launch_typed<c10::Float8_e4m3fn, 448>(input, mask, output, scales, stream);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "quant kernel launch failed: ", hipGetErrorString(error));
}
} // namespace deepgemm::masked_act_quant
