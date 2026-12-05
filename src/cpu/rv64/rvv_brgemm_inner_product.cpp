/*******************************************************************************
* Copyright 2026 ZTE Corporation
* Copyright 2026 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "common/c_types_map.hpp"
#include "common/dnnl_thread.hpp"
#include "common/memory_desc_wrapper.hpp"
#include "common/nstl.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"
#include "common/verbose.hpp"

#include "cpu/rv64/brgemm/brgemm.hpp"
#include "cpu/rv64/rvv_brgemm_inner_product.hpp"
#include "cpu/rv64/rvv_weights_layout.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace rv64 {

DEFINE_PD_CREATE(rvv_brgemm_inner_product_fwd_t::pd_t)

using namespace dnnl::impl::status;
using namespace dnnl::impl::utils;
using namespace data_type;
using namespace format_tag;

status_t rvv_brgemm_inner_product_fwd_t::pd_t::init(const engine_t *engine) {
    VDISPATCH_INNER_PRODUCT(mayiuse(v), VERBOSE_UNSUPPORTED_ISA);

    VDISPATCH_INNER_PRODUCT(is_fwd(), VERBOSE_BAD_PROPKIND);
    VDISPATCH_INNER_PRODUCT(!has_zero_dim_memory(), VERBOSE_EMPTY_TENSOR, "");
    VDISPATCH_INNER_PRODUCT(at_origin(src_md_) && at_origin(weights_md_)
                    && at_origin(dst_md_) && at_origin(bias_md_),
            VERBOSE_UNSUPPORTED_FEATURE, "submemory at a nonzero offset");

    const auto src_type = src_md(0)->data_type;
    const auto wei_type = weights_md(0)->data_type;
    const auto dst_type = dst_md(0)->data_type;
    const auto bia_type = weights_md(1)->data_type;
    // Drive the impl name by input dtype (set before any rejection below).
    isa_ = src_type == bf16 ? zvfbfwma : (src_type == f16 ? zvfh : v);
    const bool in_dt_ok = src_type == wei_type
            && (src_type == f32 || (src_type == bf16 && mayiuse(zvfbfwma))
                    || (src_type == f16 && mayiuse(zvfh)));
    // dst is f32, or f16 narrowed from the f32 accumulators (Zvfh). The
    // brgemm f16 kernel selects the narrowing store from the C data type.
    const bool dst_ok = dst_type == f32
            || (dst_type == f16 && src_type == f16 && mayiuse(zvfh));
    const bool types_ok
            = in_dt_ok && dst_ok && IMPLICATION(with_bias(), bia_type == f32);
    VDISPATCH_INNER_PRODUCT(types_ok, VERBOSE_UNSUPPORTED_DT);
    input_typesize_ = types::data_type_size(src_type);

    // No post-ops supported
    VDISPATCH_INNER_PRODUCT(
            attr()->has_default_values(primitive_attr_t::skip_mask_t::none),
            VERBOSE_UNSUPPORTED_ATTR);

    // Only support 2D tensors
    VDISPATCH_INNER_PRODUCT(src_md(0)->ndims == 2, VERBOSE_UNSUPPORTED_TAG);
    VDISPATCH_INNER_PRODUCT(weights_md(0)->ndims == 2, VERBOSE_UNSUPPORTED_TAG);
    VDISPATCH_INNER_PRODUCT(dst_md(0)->ndims == 2, VERBOSE_UNSUPPORTED_TAG);

    // Set default formats; the weights follow the kernel's M tile below
    if (src_md_.format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(src_md_, format_tag::ab));
    if (dst_md_.format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(dst_md_, format_tag::ab));
    if (bias_md_.format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(bias_md_, format_tag::x));
    VDISPATCH_INNER_PRODUCT(
            attr_.set_default_formats(dst_md(0)) == status::success,
            VERBOSE_UNSUPPORTED_TAG);

    // Shape guards — fallback to gemm_ip when brgemm is not beneficial
    VDISPATCH_INNER_PRODUCT(
            OC() >= 16, VERBOSE_IMPL_HEURISTIC_FAIL, "OC too small for brgemm");
    VDISPATCH_INNER_PRODUCT(IC_total_padded() >= 64,
            VERBOSE_IMPL_HEURISTIC_FAIL, "IC too small for brgemm");

    const memory_desc_wrapper src_d(src_md(0));
    const memory_desc_wrapper dst_d(dst_md(0));

    // Src and dst must be plain dense
    VDISPATCH_INNER_PRODUCT(src_d.blocking_desc().inner_nblks == 0
                    && dst_d.blocking_desc().inner_nblks == 0
                    && src_d.is_dense(false) && dst_d.is_dense(false),
            VERBOSE_UNSUPPORTED_TAG);

    // Src and Dst must be row-major (last stride == 1)
    VDISPATCH_INNER_PRODUCT(
            src_d.blocking_desc().strides[src_d.ndims() - 1] == 1,
            VERBOSE_UNSUPPORTED_TAG);
    VDISPATCH_INNER_PRODUCT(
            dst_d.blocking_desc().strides[dst_d.ndims() - 1] == 1,
            VERBOSE_UNSUPPORTED_TAG);

    // Create brgemm descriptor and JIT kernel
    const dim_t M = OC();
    const dim_t K = IC_total_padded();
    const dim_t LDB = K; // src row-major: stride[0] = IC
    const dim_t LDC = M; // dst row-major: stride[0] = OC

    const cpu_isa_t brg_isa
            = src_type == bf16 ? zvfbfwma : (src_type == f16 ? zvfh : v);

    brgemm_desc_t brg_desc;
    CHECK(brgemm_desc_init(&brg_desc, brg_isa, brgemm_strd, src_type, src_type,
            brgemm_col_major, 1.0f, 0.0f, M, LDB, LDC, M, MB(), K));
    // f16 dst: narrow the f32 accumulators to f16 on store. The kernel reads
    // typesize_C (2) to advance C between columns; the f32/bf16 paths keep
    // typesize_C = 4 (the accumulator width).
    if (dst_type == f16) CHECK(brgemm_desc_set_dt_c(&brg_desc, dst_type));

    // Weights: OC innermost, blocked by the kernel's M tile (ba when OC is
    // shorter than one tile), or a user ba
    const int wei_order[] = {0, 1};
    if (weights_md_.format_kind == format_kind::any)
        CHECK(init_m_blocked_md(weights_md_, 0, brg_desc.bd_block, wei_order));

    // The kernel is fitted to the tile the weights are blocked by, which may
    // not be the one chosen for `any`, and to the rows each call gets
    dim_t wei_tile = 0;
    VDISPATCH_INNER_PRODUCT(
            m_layout_tile(memory_desc_wrapper(weights_md(0)), 0, wei_tile),
            VERBOSE_UNSUPPORTED_TAG);
    const dim_t nthr = dnnl_get_max_threads();
    const dim_t rows_per_call = MB() >= nthr ? utils::div_up(MB(), nthr) : MB();
    VDISPATCH_INNER_PRODUCT_SC(
            brgemm_desc_set_weights_tile(&brg_desc,
                    wei_tile ? static_cast<int>(wei_tile) : brg_desc.bd_block,
                    rows_per_call),
            VERBOSE_UNSUPPORTED_TAG);
    dim_t lda = 0, block_stride = 0;
    VDISPATCH_INNER_PRODUCT(
            m_blocked_strides(memory_desc_wrapper(weights_md(0)), 0, 1,
                    brg_desc.bd_block, lda, block_stride),
            VERBOSE_UNSUPPORTED_TAG);
    brg_desc.LDA = lda;
    brg_desc.stride_a_m_block = block_stride;

    // Plain weights (ba) are read with stride OC * 4 bytes between K rows,
    // which two complementary guards keep from regressing; blocked weights
    // are read as contiguous M tiles.
    //
    // Guard A: When MB < 4, the JIT kernel's N-loop falls entirely into the
    // single-column tail (no pipelining). Combined with L1D cache set
    // conflicts (stride is a multiple of way_size when OC % 1024 == 0 for
    // typical 32KB 8-way L1D), this causes severe regression vs gemm_ip.
    const bool strided_wei = lda == M;
    VDISPATCH_INNER_PRODUCT(!strided_wei || MB() >= 4 || OC() % 1024 != 0,
            VERBOSE_IMPL_HEURISTIC_FAIL,
            "small MB with cache-conflicting OC stride");
    // Guard B: When MB > 4, each additional 4-column group re-loads the
    // entire A matrix from L2+. With OC >= 2048 the stride (>= 8KB) spans
    // multiple pages, causing severe TLB thrashing that compounds with the
    // repeated loads.
    VDISPATCH_INNER_PRODUCT(!strided_wei || MB() <= 4 || OC() < 2048,
            VERBOSE_IMPL_HEURISTIC_FAIL,
            "large MB with large OC causes TLB thrashing");

    brgemm_kernel_t *kernel = nullptr;
    CHECK(brgemm_kernel_create(&kernel, brg_desc));
    brg_kernel_.reset(kernel);

    return status::success;
}

status_t rvv_brgemm_inner_product_fwd_t::execute(const exec_ctx_t &ctx) const {
    auto src = CTX_IN_MEM(const char *, DNNL_ARG_SRC);
    auto wei = CTX_IN_MEM(const char *, DNNL_ARG_WEIGHTS);
    auto bia = CTX_IN_MEM(const float *, DNNL_ARG_BIAS);
    auto dst = CTX_OUT_MEM(char *, DNNL_ARG_DST);

    const int in_ts = pd()->input_typesize_;
    const int out_ts = pd()->brg_kernel_->get_brg().typesize_C;

    const dim_t MB = pd()->MB();
    const dim_t OC = pd()->OC();
    const dim_t K = pd()->IC_total_padded();

    const auto *brg_kernel = pd()->brg_kernel_.get();
    const auto &brg = brg_kernel->get_brg();
    const int bd = brg.bd_block;
    const int total_m_tiles = brg.bdb + (brg.bdb_tail > 0 ? 1 : 0);

    const int nthr = dnnl_get_max_threads();

    if (MB >= nthr) {
        // Sufficient MB rows: parallelize along N (MB) dimension only.
        // K-outer M-inner loop order in brgemm_kernel_execute gives
        // best B data reuse in L1D cache across M tiles.
        parallel(0, [&](int ithr, int nthr_actual) {
            dim_t n_start {0}, n_end {0};
            balance211(MB, nthr_actual, ithr, n_start, n_end);
            const dim_t n_work = n_end - n_start;
            if (n_work <= 0) return;

            brgemm_kernel_execute(brg_kernel, wei, src + (n_start * K) * in_ts,
                    dst + (n_start * OC) * out_ts, n_work, 0.0f, bia);
        });
    } else {
        // MB < nthr: not enough rows for 1D parallelism.
        // Distribute work across M (OC) tiles so all cores are utilized.
        // Each thread processes ALL MB rows for its assigned M tile range.
        const dim_t BK = brg.get_k_block();

        parallel(0, [&](int ithr, int nthr_actual) {
            dim_t mt_start {0}, mt_end {0};
            balance211(
                    (dim_t)total_m_tiles, nthr_actual, ithr, mt_start, mt_end);

            for (dim_t mt = mt_start; mt < mt_end; mt++) {
                const int m_size = (mt < brg.bdb) ? bd : brg.bdb_tail;
                const dim_t m_offset = mt * bd;

                for (dim_t kb = 0; kb < K; kb += BK) {
                    const dim_t K_inner = nstl::min(BK, K - kb);
                    const float beta_kb = (kb == 0) ? 0.0f : 1.0f;

                    brgemm_kernel_params_t p;
                    p.ptr_A = wei
                            + (mt * brg.stride_a_m_block + kb * brg.LDA)
                                    * in_ts;
                    p.ptr_B = src + kb * in_ts;
                    p.ptr_C = dst + m_offset * out_ts;
                    p.N = MB;
                    p.M = m_size;
                    p.K = K_inner;
                    p.beta = beta_kb;
                    p.ptr_bias = (kb == 0 && bia) ? bia + m_offset : nullptr;
                    (*brg_kernel)(&p);
                }
            }
        });
    }

    return status::success;
}

} // namespace rv64
} // namespace cpu
} // namespace impl
} // namespace dnnl
