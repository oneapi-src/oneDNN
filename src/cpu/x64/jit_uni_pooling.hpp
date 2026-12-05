/*******************************************************************************
* Copyright 2017 Intel Corporation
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

#ifndef CPU_X64_JIT_UNI_POOLING_HPP
#define CPU_X64_JIT_UNI_POOLING_HPP

#include <assert.h>
#include <memory>

#include "common/c_types_map.hpp"
#include "common/dnnl_thread.hpp"
#include "common/primitive.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"

#include "cpu/cpu_pooling_pd.hpp"
#include "cpu/x64/jit_uni_pool_kernel.hpp"
#include "cpu/x64/jit_uni_reorder.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {

namespace jit_uni_pooling_utils {
struct trans_wrapper_t;
struct trans_context_t;

bool is_supported_dt(cpu_isa_t isa, data_type_t dt, bool is_fwd);
} // namespace jit_uni_pooling_utils

// The implementation is compiled once for all ISAs; `isa` is a runtime
// argument of `pd_t::init`. `jit_uni_pooling_fwd_t` below only provides a
// distinct type per ISA for implementation lists.
struct jit_uni_pooling_fwd_base_t : public primitive_t {
    struct pd_t : public cpu_pooling_fwd_pd_t {
        using cpu_pooling_fwd_pd_t::cpu_pooling_fwd_pd_t;

        jit_pool_conf_t jpp_;
        // `jpp_.isa` may be promoted beyond the implementation ISA, while the
        // kernel needs the latter to pick its code paths.
        cpu_isa_t isa_ = isa_undef;

    protected:
        status_t init(const engine_t *engine, cpu_isa_t isa);
    };

    explicit jit_uni_pooling_fwd_base_t(const pd_t *apd);
    ~jit_uni_pooling_fwd_base_t() override;

    status_t init(engine_t *engine) override;

    status_t execute(const exec_ctx_t &ctx) const override {
        if (pd()->ndims() == 5)
            execute_forward_3d(ctx);
        else
            execute_forward(ctx);

        return status::success;
    }

private:
    void execute_forward(const exec_ctx_t &ctx) const;
    void execute_forward_3d(const exec_ctx_t &ctx) const;
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }
    status_t init_ncsp_trans_ctx();

    std::unique_ptr<jit_generator_t> kernel_;
    std::unique_ptr<jit_uni_pooling_utils::trans_context_t> trans_ctx_;
};

template <cpu_isa_t isa>
struct jit_uni_pooling_fwd_t : public jit_uni_pooling_fwd_base_t {
    struct pd_t : public jit_uni_pooling_fwd_base_t::pd_t {
        using base_pd_t = jit_uni_pooling_fwd_base_t::pd_t;
        using base_pd_t::base_pd_t;

        DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("jit:", jpp_.isa, ""),
                jit_uni_pooling_fwd_t);

        status_t init(const engine_t *engine) {
            return base_pd_t::init(engine, isa);
        }
    };

    explicit jit_uni_pooling_fwd_t(const pd_t *apd)
        : jit_uni_pooling_fwd_base_t(apd) {}
};

// See `jit_uni_pooling_fwd_base_t` for the reasoning behind the base class.
struct jit_uni_pooling_bwd_base_t : public primitive_t {
    struct pd_t : public cpu_pooling_bwd_pd_t {
        using cpu_pooling_bwd_pd_t::cpu_pooling_bwd_pd_t;

        jit_pool_conf_t jpp_;
        cpu_isa_t isa_ = isa_undef;

    protected:
        status_t init(const engine_t *engine, cpu_isa_t isa);
    };

    explicit jit_uni_pooling_bwd_base_t(const pd_t *apd);
    ~jit_uni_pooling_bwd_base_t() override;

    status_t init(engine_t *engine) override;

    status_t execute(const exec_ctx_t &ctx) const override {
        auto diff_dst = CTX_IN_MEM(const char *, DNNL_ARG_DIFF_DST);
        auto ws = CTX_IN_MEM(const char *, DNNL_ARG_WORKSPACE);
        auto diff_src = CTX_OUT_MEM(char *, DNNL_ARG_DIFF_SRC);

        if (pd()->ndims() == 5)
            execute_backward_3d(diff_dst, ws, diff_src, ctx);
        else
            execute_backward(diff_dst, ws, diff_src, ctx);

        return status::success;
    }

private:
    void execute_backward(const char *diff_dst, const char *indices,
            char *diff_src, const exec_ctx_t &ctx) const;
    void execute_backward_3d(const char *diff_dst, const char *indices,
            char *diff_src, const exec_ctx_t &ctx) const;
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }
    status_t init_ncsp_trans_ctx();

    std::unique_ptr<jit_generator_t> kernel_;
    std::unique_ptr<jit_uni_pooling_utils::trans_context_t> trans_ctx_;
};

template <cpu_isa_t isa>
struct jit_uni_pooling_bwd_t : public jit_uni_pooling_bwd_base_t {
    struct pd_t : public jit_uni_pooling_bwd_base_t::pd_t {
        using base_pd_t = jit_uni_pooling_bwd_base_t::pd_t;
        using base_pd_t::base_pd_t;

        DECLARE_COMMON_PD_T(JIT_IMPL_NAME_HELPER("jit:", jpp_.isa, ""),
                jit_uni_pooling_bwd_t);

        status_t init(const engine_t *engine) {
            return base_pd_t::init(engine, isa);
        }
    };

    explicit jit_uni_pooling_bwd_t(const pd_t *apd)
        : jit_uni_pooling_bwd_base_t(apd) {}
};

} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif

// vim: et ts=4 sw=4 cindent cino+=l0,\:4,N-s
