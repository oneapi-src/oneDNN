/*******************************************************************************
* Copyright 2019 Intel Corporation
* Copyright 2020-2024 FUJITSU LIMITED
* Copyright 2025-2026 Arm Ltd. and affiliates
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

#ifndef CPU_AARCH64_JIT_UNI_SOFTMAX_HPP
#define CPU_AARCH64_JIT_UNI_SOFTMAX_HPP

#include <memory>

#include "common/c_types_map.hpp"
#include "common/dnnl_thread.hpp"
#include "common/memory_tracking.hpp"
#include "common/primitive.hpp"
#include "common/utils.hpp"
#include "common/verbose_msg.hpp"

#include "cpu/aarch64/cpu_isa_traits.hpp"
#include "cpu/cpu_softmax_pd.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {

namespace softmax_impl {
template <cpu_isa_t isa>
struct driver_t;
}

template <cpu_isa_t isa>
struct jit_uni_softmax_fwd_t : public primitive_t {
    struct pd_t : public cpu_softmax_fwd_pd_t {
        using cpu_softmax_fwd_pd_t::cpu_softmax_fwd_pd_t;

        DECLARE_COMMON_PD_T(
                JIT_IMPL_NAME_HELPER("jit:", isa, ""), jit_uni_softmax_fwd_t);

        status_t init(const engine_t *engine) {
            using namespace data_type;
            using skip_mask_t = primitive_attr_t::skip_mask_t;

            const auto src_dt = src_md()->data_type;
            const auto dst_dt = dst_md()->data_type;

            VDISPATCH_SOFTMAX(mayiuse(isa), VERBOSE_UNSUPPORTED_ISA);
            VDISPATCH_SOFTMAX(is_fwd(), VERBOSE_BAD_PROPKIND);
            VDISPATCH_SOFTMAX(
                    !has_zero_dim_memory(), "zero dims are not supported");

            VDISPATCH_SOFTMAX(utils::one_of(src_dt, f32, bf16, f16, s8, u8)
                            && utils::one_of(dst_dt, f32, bf16, f16, s8, u8),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(
                    IMPLICATION(isa == asimd,
                            (utils::one_of(src_dt, f32, f16)
                                    && utils::one_of(dst_dt, f32, f16))),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(IMPLICATION(utils::one_of(f16, src_dt, dst_dt),
                                      mayiuse_f16()),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(IMPLICATION(utils::one_of(bf16, src_dt, dst_dt),
                                      mayiuse_bf16()),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(attr()->has_default_values(skip_mask_t::scales),
                    VERBOSE_UNSUPPORTED_ATTR);

            VDISPATCH_SOFTMAX(attr_scales_ok(), VERBOSE_UNSUPPORTED_SCALES_CFG);

            VDISPATCH_SOFTMAX(set_default_formats() == status::success,
                    VERBOSE_UNSUPPORTED_FORMAT_KIND);

            const memory_desc_wrapper src_d(src_md());
            VDISPATCH_SOFTMAX(
                    src_d.is_plain(), VERBOSE_UNSUPPORTED_TAG_S, "src");
            VDISPATCH_SOFTMAX(src_d.is_dense()
                            && src_d.blocking_desc().strides[axis()] == 1,
                    VERBOSE_UNSUPPORTED_MEM_STRIDE);

            const bool src_and_dst_match = src_d.similar_to(
                    memory_desc_wrapper(dst_md()), true, false, 0);
            VDISPATCH_SOFTMAX(src_and_dst_match, VERBOSE_TENSOR_FORMAT_MISMATCH,
                    "src", "dst");

            nthr_ = dnnl_get_max_threads();
            init_scratchpad();

            return status::success;
        }

        int nthr_; // To not exceed the limit in execute used for set up.

    private:
        void init_scratchpad() {
            if (utils::one_of(dst_md()->data_type, data_type::u8, data_type::s8,
                        data_type::bf16, data_type::f16)) {
                auto scratchpad = scratchpad_registry().registrar();
                scratchpad.template book<char>(
                        memory_tracking::names::key_softmax_interim_store,
                        axis_size(true) * sizeof(float) * nthr_);
            }
        }
    };

    jit_uni_softmax_fwd_t(const pd_t *apd);
    ~jit_uni_softmax_fwd_t() override;

    status_t init(engine_t *engine) override;

    status_t execute(const exec_ctx_t &ctx) const override;

private:
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }
    std::unique_ptr<softmax_impl::driver_t<isa>> softmax_driver_;

    DNNL_DISALLOW_COPY_AND_ASSIGN(jit_uni_softmax_fwd_t);
};

template <cpu_isa_t isa>
struct jit_uni_softmax_bwd_t : public primitive_t {
    struct pd_t : public cpu_softmax_bwd_pd_t {
        using cpu_softmax_bwd_pd_t::cpu_softmax_bwd_pd_t;

        DECLARE_COMMON_PD_T(
                JIT_IMPL_NAME_HELPER("jit:", isa, ""), jit_uni_softmax_bwd_t);

        status_t init(const engine_t *engine) {
            using namespace data_type;
            const auto diff_src_dt = diff_src_md()->data_type;
            const auto dst_dt = dst_md()->data_type;
            const auto diff_dst_dt = diff_dst_md()->data_type;

            VDISPATCH_SOFTMAX(mayiuse(isa), VERBOSE_UNSUPPORTED_ISA);
            VDISPATCH_SOFTMAX(!is_fwd(), VERBOSE_BAD_PROPKIND);
            VDISPATCH_SOFTMAX(
                    !has_zero_dim_memory(), "zero dims are not supported");
            VDISPATCH_SOFTMAX(utils::one_of(diff_src_dt, f32, f16, bf16)
                            && utils::one_of(dst_dt, f32, f16, bf16)
                            && utils::one_of(diff_dst_dt, f32, f16, bf16),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(IMPLICATION(utils::one_of(f16, diff_src_dt,
                                                  dst_dt, diff_dst_dt),
                                      mayiuse_f16()),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(IMPLICATION(utils::one_of(bf16, diff_src_dt,
                                                  dst_dt, diff_dst_dt),
                                      mayiuse_bf16()),
                    VERBOSE_UNSUPPORTED_DT);

            VDISPATCH_SOFTMAX(
                    attr()->has_default_values(), VERBOSE_UNSUPPORTED_ATTR);

            VDISPATCH_SOFTMAX(set_default_formats() == status::success,
                    VERBOSE_UNSUPPORTED_FORMAT_KIND);

            const memory_desc_wrapper diff_src_d(diff_src_md());
            const memory_desc_wrapper diff_dst_d(diff_dst_md());
            VDISPATCH_SOFTMAX(diff_src_d.is_plain(), VERBOSE_UNSUPPORTED_TAG_S,
                    "diff_src");
            VDISPATCH_SOFTMAX(diff_src_d.is_dense()
                            && diff_src_d.blocking_desc().strides[axis()] == 1,
                    VERBOSE_UNSUPPORTED_MEM_STRIDE);

            const bool diff_src_and_diff_dst_match
                    = diff_src_d.similar_to(diff_dst_d, true, false, 0);
            VDISPATCH_SOFTMAX(diff_src_and_diff_dst_match,
                    VERBOSE_TENSOR_FORMAT_MISMATCH, "diff_src", "diff_dst");

            const bool dst_and_diff_dst_match
                    = memory_desc_wrapper(dst_md()) == diff_dst_d;
            VDISPATCH_SOFTMAX(dst_and_diff_dst_match,
                    VERBOSE_TENSOR_FORMAT_MISMATCH, "dst", "diff_dst");

            return status::success;
        }
    };

    jit_uni_softmax_bwd_t(const pd_t *apd);
    ~jit_uni_softmax_bwd_t() override;

    status_t init(engine_t *engine) override;

    status_t execute(const exec_ctx_t &ctx) const override;

private:
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }

    std::unique_ptr<softmax_impl::driver_t<isa>> softmax_driver_;

    DNNL_DISALLOW_COPY_AND_ASSIGN(jit_uni_softmax_bwd_t);
};

} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif

// vim: et ts=4 sw=4 cindent cino+=l0,\:4,N-s
