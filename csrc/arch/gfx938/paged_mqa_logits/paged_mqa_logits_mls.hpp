// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/persistent_work.cuh"

namespace deepgemm {

struct PagedMqaFp8PackedArgs {
    const uint8_t* q;
    const uint8_t* kv;
    const float* weights;
    PagedMqaContext context;
    const int* table;
    float* logits;
    int width;
    int table_stride;
    int batch_size;
    int query_shift;
};

struct PagedMqaFp8GroupArgs {
    const uint8_t* q;
    const uint8_t* kv;
    const float* weights;
    PagedMqaContext context;
    const int* table;
    float* logits;
    int64_t kv_stride;
    int64_t table_stride;
    int64_t logits_stride;
    int batch_size;
    int page_size;
    int page_shift;
    int table_cols;
};

template <int Heads, int Tiles, bool SingleQuery>
__global__ void paged_mqa_logits_fp8(PagedMqaFp8PackedArgs args);

template <int Heads, int Page, int Tiles>
__global__ void paged_mqa_logits_fp8_mls_group_kernel(PagedMqaFp8GroupArgs args);

} // namespace deepgemm
