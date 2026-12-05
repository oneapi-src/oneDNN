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
#include "common/nstl.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"
#include "common/verbose.hpp"

#include "cpu/rv64/brgemm/brgemm.hpp"
#include "cpu/rv64/rvv_brgemm_conv.hpp"
#include "cpu/rv64/rvv_weights_layout.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace rv64 {

DEFINE_PD_CREATE(rvv_brgemm_convolution_fwd_t::pd_t)

using namespace dnnl::impl::status;
using namespace dnnl::impl::utils;
using namespace data_type;

status_t rvv_brgemm_convolution_fwd_t::pd_t::init(const engine_t *engine) {
    using namespace data_type;

    // Drive the impl name by input dtype (set before any rejection below).
    const auto name_src_dt = src_md(0)->data_type;
    isa_ = name_src_dt == bf16 ? zvfbfwma : (name_src_dt == f16 ? zvfh : v);

    VDISPATCH_CONV(mayiuse(v), VERBOSE_UNSUPPORTED_ISA);
    VDISPATCH_CONV(is_fwd(), VERBOSE_BAD_PROPKIND);
    VDISPATCH_CONV(set_default_alg_kind(alg_kind::convolution_direct),
            VERBOSE_BAD_ALGORITHM);
    VDISPATCH_CONV(!has_zero_dim_memory(), VERBOSE_EMPTY_TENSOR, "");
    VDISPATCH_CONV(at_origin(src_md_) && at_origin(weights_md_)
                    && at_origin(dst_md_) && at_origin(bias_md_),
            VERBOSE_UNSUPPORTED_FEATURE, "submemory at a nonzero offset");

    const auto dst_type = dst_md(0)->data_type;
    VDISPATCH_CONV(attr()->has_default_values(
                           primitive_attr_t::skip_mask_t::post_ops, dst_type),
            VERBOSE_UNSUPPORTED_ATTR);

    // Only no-post-ops or sum-at-position-0 supported.
    const auto &po = attr()->post_ops_;
    bool post_ops_ok = true;
    for (int i = 0; i < po.len(); i++) {
        const auto &e = po.entry_[i];
        if (e.is_sum()) {
            if (i != 0) {
                post_ops_ok = false;
                break;
            }
        } else {
            post_ops_ok = false;
            break;
        }
    }
    VDISPATCH_CONV(post_ops_ok, VERBOSE_UNSUPPORTED_POSTOP);

    VDISPATCH_CONV_SC(brgemm_convolution_utils::init_conf(jcp_, *desc(),
                              src_md_, weights_md_, dst_md_, bias_md_, attr_,
                              dnnl_get_max_threads()),
            VERBOSE_PRIMITIVE_CREATION_FAIL, "brgemm_conv");

    // Create the JIT BRGEMM kernel for the convolution's GEMM shape.
    const dim_t M = jcp_.oc;
    const dim_t K = jcp_.ic;
    const dim_t OC_all = static_cast<dim_t>(jcp_.ngroups) * jcp_.oc;
    const dim_t IC_all = static_cast<dim_t>(jcp_.ngroups) * jcp_.ic;
    const dim_t LDB = static_cast<dim_t>(jcp_.stride_w) * IC_all;
    const dim_t LDC = OC_all;

    const cpu_isa_t brg_isa = jcp_.src_dt == data_type::bf16
            ? zvfbfwma
            : (jcp_.src_dt == data_type::f16 ? zvfh : v);

    brgemm_desc_t brg_desc;
    CHECK(brgemm_desc_init(&brg_desc, brg_isa, brgemm_strd, jcp_.src_dt,
            jcp_.src_dt, brgemm_col_major, 1.0f, 1.0f, OC_all, LDB, LDC, M,
            jcp_.ow, K));

    // Weights: OC innermost, blocked by the kernel's M tile under the groups
    // (plain when OC is shorter than one tile), each kernel position an
    // IC x OC panel; or a user hwio/hwigo
    const int ndims = jcp_.ndims;
    const int goff = with_groups() ? 1 : 0;
    const int wei_ndims = ndims + goff;
    const int o_dim = goff, i_dim = goff + 1;
    if (weights_md_.format_kind == format_kind::any) {
        int order[DNNL_MAX_NDIMS];
        int n = 0;
        if (with_groups()) order[n++] = 0;
        order[n++] = o_dim;
        for (int d = i_dim + 1; d < wei_ndims; ++d)
            order[n++] = d;
        order[n++] = i_dim;
        CHECK(init_m_blocked_md(weights_md_, o_dim, brg_desc.bd_block, order));
    }
    const memory_desc_wrapper wei_d(weights_md(0));

    // The kernel is fitted to the tile the weights are blocked by, which may
    // not be the one chosen for `any`, and to the output row
    dim_t wei_tile = 0;
    VDISPATCH_CONV(
            m_layout_tile(wei_d, o_dim, wei_tile), VERBOSE_UNSUPPORTED_TAG);
    VDISPATCH_CONV_SC(
            brgemm_desc_set_weights_tile(&brg_desc,
                    wei_tile ? static_cast<int>(wei_tile) : brg_desc.bd_block,
                    jcp_.ow),
            VERBOSE_UNSUPPORTED_TAG);
    dim_t lda = 0, block_stride = 0;
    VDISPATCH_CONV(m_blocked_strides(wei_d, o_dim, i_dim, brg_desc.bd_block,
                           lda, block_stride),
            VERBOSE_UNSUPPORTED_TAG);
    brg_desc.LDA = lda;
    brg_desc.stride_a_m_block = block_stride;

    const auto &wei_str = wei_d.blocking_desc().strides;
    wei_g_str_ = with_groups() ? wei_str[0] : 0;
    wei_kd_str_ = ndims == 5 ? wei_str[i_dim + 1] : 0;
    wei_kh_str_ = ndims >= 4 ? wei_str[wei_ndims - 2] : 0;
    wei_kw_str_ = wei_str[wei_ndims - 1];

    brgemm_kernel_t *kernel = nullptr;
    CHECK(brgemm_kernel_create(&kernel, brg_desc));
    brg_kernel_.reset(kernel);

    return status::success;
}

status_t rvv_brgemm_convolution_fwd_t::execute(const exec_ctx_t &ctx) const {
    const auto &jcp = pd()->jcp_;

    auto src = CTX_IN_MEM(const char *, DNNL_ARG_SRC);
    auto wei = CTX_IN_MEM(const char *, DNNL_ARG_WEIGHTS);
    auto bia = CTX_IN_MEM(const float *, DNNL_ARG_BIAS);
    auto dst = CTX_OUT_MEM(float *, DNNL_ARG_DST);

    const int in_ts = types::data_type_size(pd()->jcp_.src_dt);

    const int G = jcp.ngroups;
    const int IC = jcp.ic; // per group
    const int OC = jcp.oc; // per group
    const int IC_all = G * IC;
    const int OC_all = G * OC;

    const int IH = (jcp.ndims >= 4) ? jcp.ih : 1;
    const int IW = jcp.iw;
    const int OD = (jcp.ndims >= 5) ? jcp.od : 1;
    const int OH = (jcp.ndims >= 4) ? jcp.oh : 1;
    const int OW = jcp.ow;

    const int KD = (jcp.ndims >= 5) ? jcp.kd : 1;
    const int KH = (jcp.ndims >= 4) ? jcp.kh : 1;
    const int KW = jcp.kw;

    const int SD = (jcp.ndims >= 5) ? jcp.stride_d : 1;
    const int SH = (jcp.ndims >= 4) ? jcp.stride_h : 1;
    const int SW = jcp.stride_w;

    // Dilation step = dilate + 1.
    const int DD = (jcp.ndims >= 5) ? jcp.dilate_d + 1 : 1;
    const int DH = (jcp.ndims >= 4) ? jcp.dilate_h + 1 : 1;
    const int DW = jcp.dilate_w + 1;

    const int FP = (jcp.ndims >= 5) ? jcp.f_pad : 0;
    const int TP = (jcp.ndims >= 4) ? jcp.t_pad : 0;
    const int LP = jcp.l_pad;

    const int ID = (jcp.ndims >= 5) ? jcp.id : 1;

    // Source strides (nhwc / nwc / ndhwc).
    const dim_t src_w_str = IC_all;
    const dim_t src_h_str = static_cast<dim_t>(IW) * IC_all;
    const dim_t src_d_str = static_cast<dim_t>(IH) * src_h_str;
    const dim_t src_mb_str = static_cast<dim_t>(ID) * src_d_str;

    // Dest strides.
    const dim_t dst_h_str = static_cast<dim_t>(OW) * OC_all;
    const dim_t dst_d_str = static_cast<dim_t>(OH) * dst_h_str;
    const dim_t dst_mb_str = static_cast<dim_t>(OD) * dst_d_str;

    const dim_t wei_g_str = pd()->wei_g_str_;
    const dim_t wei_kd_str = pd()->wei_kd_str_;
    const dim_t wei_kh_str = pd()->wei_kh_str_;
    const dim_t wei_kw_str = pd()->wei_kw_str_;

    const auto *brg_kernel = pd()->brg_kernel_.get();

    {
        // Parallel over (mb, groups, od, oh) for good multi-core scaling.
        // Each thread handles one or more output rows independently.
        const dim_t work = static_cast<dim_t>(jcp.mb) * G * OD * OH;

        parallel(jcp.nthr, [&](const int ithr, const int nthr) {
            dim_t start {0}, end {0};
            balance211(work, nthr, ithr, start, end);

            int n {0}, g {0}, od {0}, oh {0};
            nd_iterator_init(start, n, jcp.mb, g, G, od, OD, oh, OH);

            for (dim_t iwork = start; iwork < end; iwork++) {
                float *dst_row = dst + n * dst_mb_str + od * dst_d_str
                        + oh * dst_h_str + g * OC;

                if (!jcp.with_sum) {
                    if (jcp.with_bias) {
                        const float *bia_g = bia + g * OC;
                        for (int ow = 0; ow < OW; ow++)
                            for (int oc = 0; oc < OC; oc++)
                                dst_row[ow * OC_all + oc] = bia_g[oc];
                    } else {
                        for (int ow = 0; ow < OW; ow++)
                            for (int oc = 0; oc < OC; oc++)
                                dst_row[ow * OC_all + oc] = 0.0f;
                    }
                }

                for (int kd = 0; kd < KD; kd++) {
                    const int id = od * SD + kd * DD - FP;
                    if (id < 0 || id >= ID) continue;

                    for (int kh = 0; kh < KH; kh++) {
                        const int ih = oh * SH + kh * DH - TP;
                        if (ih < 0 || ih >= IH) continue;

                        for (int kw = 0; kw < KW; kw++) {
                            const int iw_base = kw * DW - LP;
                            int ow_s = 0;
                            if (iw_base < 0) ow_s = (-iw_base + SW - 1) / SW;
                            int ow_e = nstl::min(
                                    OW, (IW - iw_base + SW - 1) / SW);
                            const dim_t valid_ow = ow_e - ow_s;
                            if (valid_ow <= 0) continue;
                            const int iw_start = iw_base + ow_s * SW;

                            const char *A = wei
                                    + (g * wei_g_str + kd * wei_kd_str
                                              + kh * wei_kh_str
                                              + kw * wei_kw_str)
                                            * in_ts;
                            const char *B = src
                                    + (n * src_mb_str + id * src_d_str
                                              + ih * src_h_str
                                              + iw_start * src_w_str + g * IC)
                                            * in_ts;
                            float *C = dst_row + ow_s * OC_all;

                            brgemm_kernel_execute(
                                    brg_kernel, A, B, C, valid_ow, 1.0f);
                        }
                    }
                }

                if (jcp.with_sum && jcp.with_bias) {
                    const float *bia_g = bia + g * OC;
                    for (int ow = 0; ow < OW; ow++) {
                        float *d = dst_row + ow * OC_all;
                        for (int oc = 0; oc < OC; oc++)
                            d[oc] += bia_g[oc];
                    }
                }

                nd_iterator_step(n, jcp.mb, g, G, od, OD, oh, OH);
            }
        });
    }

    return status::success;
}

} // namespace rv64
} // namespace cpu
} // namespace impl
} // namespace dnnl
