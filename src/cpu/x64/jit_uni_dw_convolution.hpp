/*******************************************************************************
* Copyright 2019 Intel Corporation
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

#ifndef CPU_X64_JIT_UNI_DW_CONVOLUTION_HPP
#define CPU_X64_JIT_UNI_DW_CONVOLUTION_HPP

#include "common/c_types_map.hpp"
#include "common/memory_tracking.hpp"
#include "common/primitive.hpp"

#include "cpu/cpu_convolution_pd.hpp"
#include "cpu/x64/cpu_barrier.hpp"
#include "cpu/x64/cpu_reducer.hpp"

#include "cpu/x64/jit_uni_dw_conv_kernel_utils.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {

// The implementation is compiled once for all ISAs; `isa` is a runtime
// argument of `pd_t::init`. `jit_uni_dw_convolution_fwd_t` below only provides
// a distinct type per ISA for implementation lists and 1x1 fusion.
struct jit_uni_dw_convolution_fwd_base_t : public primitive_t {
    struct pd_t : public cpu_convolution_fwd_pd_t {
        // Note: check `USING_INHERITED_IS_IMPOSSIBLE` comment in other files
        // for details why this ctor can't be removed.
        pd_t(const op_desc_t *adesc, const primitive_attr_t *attr,
                const base_class *hint_fwd_pd)
            : cpu_convolution_fwd_pd_t(adesc, attr, hint_fwd_pd) {}

        jit_conv_conf_t jcp_ = utils::zero<decltype(jcp_)>();

    protected:
        status_t init(const engine_t *engine, cpu_isa_t isa);
    };

    explicit jit_uni_dw_convolution_fwd_base_t(const pd_t *apd)
        : primitive_t(apd) {}

    status_t init(engine_t *engine) override {
        CHECK(safe_ptr_assign(kernel_,
                new jit_uni_dw_conv_fwd_kernel_t(
                        pd()->jcp_, *pd()->dst_md(0))));
        return kernel_->create_kernel();
    }

    status_t execute(const exec_ctx_t &ctx) const override {
        execute_forward(ctx);
        return status::success;
    }

private:
    void execute_forward(const exec_ctx_t &ctx) const;
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }

    std::unique_ptr<jit_uni_dw_conv_fwd_kernel_t> kernel_;
};

template <cpu_isa_t isa>
struct jit_uni_dw_convolution_fwd_t : public jit_uni_dw_convolution_fwd_base_t {
    struct pd_t : public jit_uni_dw_convolution_fwd_base_t::pd_t {
        using base_pd_t = jit_uni_dw_convolution_fwd_base_t::pd_t;

        // Note: check `USING_INHERITED_IS_IMPOSSIBLE` comment in other files
        // for details why this ctor can't be removed.
        pd_t(const op_desc_t *adesc, const primitive_attr_t *attr,
                const typename pd_t::base_class *hint_fwd_pd)
            : base_pd_t(adesc, attr, hint_fwd_pd) {}

        DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("jit_dw:", jcp_.isa, ""),
                jit_uni_dw_convolution_fwd_t);

        status_t init(const engine_t *engine) {
            return base_pd_t::init(engine, isa);
        }
    };

    explicit jit_uni_dw_convolution_fwd_t(const pd_t *apd)
        : jit_uni_dw_convolution_fwd_base_t(apd) {}
};

// See `jit_uni_dw_convolution_fwd_base_t` for the reasoning behind the base
// class.
struct jit_uni_dw_convolution_bwd_data_base_t : public primitive_t {
    struct pd_t : public cpu_convolution_bwd_data_pd_t {
        using cpu_convolution_bwd_data_pd_t::cpu_convolution_bwd_data_pd_t;

        jit_conv_conf_t jcp_ = utils::zero<decltype(jcp_)>();

    protected:
        status_t init(const engine_t *engine, cpu_isa_t isa);
    };

    explicit jit_uni_dw_convolution_bwd_data_base_t(const pd_t *apd)
        : primitive_t(apd) {}

    status_t init(engine_t *engine) override {
        CHECK(safe_ptr_assign(
                kernel_, new jit_uni_dw_conv_bwd_data_kernel_t(pd()->jcp_)));
        return kernel_->create_kernel();
    }

    status_t execute(const exec_ctx_t &ctx) const override {
        execute_backward_data(ctx);
        return status::success;
    }

private:
    void execute_backward_data(const exec_ctx_t &ctx) const;
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }

    std::unique_ptr<jit_uni_dw_conv_bwd_data_kernel_t> kernel_;
};

template <cpu_isa_t isa>
struct jit_uni_dw_convolution_bwd_data_t
    : public jit_uni_dw_convolution_bwd_data_base_t {
    struct pd_t : public jit_uni_dw_convolution_bwd_data_base_t::pd_t {
        using base_pd_t = jit_uni_dw_convolution_bwd_data_base_t::pd_t;
        using base_pd_t::base_pd_t;

        DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("jit_dw:", jcp_.isa, ""),
                jit_uni_dw_convolution_bwd_data_t);

        status_t init(const engine_t *engine) {
            return base_pd_t::init(engine, isa);
        }
    };

    explicit jit_uni_dw_convolution_bwd_data_t(const pd_t *apd)
        : jit_uni_dw_convolution_bwd_data_base_t(apd) {}
};

// See `jit_uni_dw_convolution_fwd_base_t` for the reasoning behind the base
// class.
struct jit_uni_dw_convolution_bwd_weights_base_t : public primitive_t {
    struct pd_t : public cpu_convolution_bwd_weights_pd_t {
        using cpu_convolution_bwd_weights_pd_t::
                cpu_convolution_bwd_weights_pd_t;

        jit_conv_conf_t jcp_ = utils::zero<decltype(jcp_)>();

    protected:
        status_t init(const engine_t *engine, cpu_isa_t isa);
    };

    explicit jit_uni_dw_convolution_bwd_weights_base_t(const pd_t *apd);

    status_t init(engine_t *engine) override {
        CHECK(safe_ptr_assign(
                kernel_, new jit_uni_dw_conv_bwd_weights_kernel_t(pd()->jcp_)));
        CHECK(kernel_->create_kernel());

        const auto jcp = &pd()->jcp_;
        const int reduction = jcp->nthr_mb * jcp->nthr_oh;
        if (reduction > 1) {
            CHECK(safe_ptr_assign(
                    acc_ker_, new cpu_accumulator_1d_t<data_type::f32>()));
            CHECK(acc_ker_->create_kernel());
        }
        return status::success;
    }

    status_t execute(const exec_ctx_t &ctx) const override;

private:
    void execute_backward_weights(const exec_ctx_t &ctx) const;
    void execute_reduction(const exec_ctx_t &ctx) const;
    void execute_reduction_bf16(const exec_ctx_t &ctx) const;
    void execute_backward_weights_nxc(const exec_ctx_t &ctx) const;
    void execute_reduction_nxc(const exec_ctx_t &ctx) const;
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }

    std::unique_ptr<cpu_accumulator_1d_t<data_type::f32>> acc_ker_;
    std::unique_ptr<jit_uni_dw_conv_bwd_weights_kernel_t> kernel_;
};

template <cpu_isa_t isa>
struct jit_uni_dw_convolution_bwd_weights_t
    : public jit_uni_dw_convolution_bwd_weights_base_t {
    struct pd_t : public jit_uni_dw_convolution_bwd_weights_base_t::pd_t {
        using base_pd_t = jit_uni_dw_convolution_bwd_weights_base_t::pd_t;
        using base_pd_t::base_pd_t;

        DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("jit_dw:", jcp_.isa, ""),
                jit_uni_dw_convolution_bwd_weights_t);

        status_t init(const engine_t *engine) {
            return base_pd_t::init(engine, isa);
        }
    };

    explicit jit_uni_dw_convolution_bwd_weights_t(const pd_t *apd)
        : jit_uni_dw_convolution_bwd_weights_base_t(apd) {}
};

} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
