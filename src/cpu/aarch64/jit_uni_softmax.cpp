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

#include <cassert>
#include <cstdint>
#include <memory>

#include "common/c_types_map.hpp"
#include "common/compiler_workarounds.hpp"
#include "common/dnnl_thread.hpp"
#include "common/memory_tracking.hpp"
#include "common/type_helpers.hpp"
#include "common/utils.hpp"

#include "cpu/aarch64/cpu_isa_traits.hpp"
#include "cpu/aarch64/injectors/jit_uni_eltwise_injector.hpp"
#include "cpu/aarch64/jit_generator.hpp"
#include "cpu/aarch64/jit_uni_softmax.hpp"
#include "cpu/aarch64/utils/jit_io_helper.hpp"
#include "cpu/cpu_primitive.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace aarch64 {

DEFINE_PD_CREATE(jit_uni_softmax_fwd_t::pd_t)
DEFINE_PD_CREATE(jit_uni_softmax_bwd_t::pd_t)

using namespace Xbyak_aarch64;

namespace softmax_impl {
struct kernel_t {
    struct call_params_t {
        // keep all sizes at 8 bytes -- jit code expects this
        const void *src; // src doubles as diff_src
        const void *dst;
        const void *diff_dst;
        const void *interim; // scratch memory for intermediate storage
        const void *src_scales; // src_scales defined for all data type cases
        const void *dst_scales; // dst_scales defined for all data type cases
    };

    static std::unique_ptr<kernel_t> create(
            cpu_isa_t isa, const softmax_pd_t *pd);

    virtual void execute(const call_params_t *kernel_params) const = 0;

    virtual status_t create_kernel() = 0;

    virtual ~kernel_t() = default;
};

template <cpu_isa_t isa>
struct jit_softmax_dense_kernel_t : public kernel_t, public jit_generator_t {
    DECLARE_CPU_JIT_AUX_FUNCTIONS(jit_softmax_t)
    using TReg = typename cpu_isa_traits<isa>::TReg;

    jit_softmax_dense_kernel_t(const softmax_pd_t *pd);

    const softmax_pd_t *pd_;
    const memory_desc_wrapper src_d_, dst_d_, diff_dst_d_;

    void execute(const kernel_t::call_params_t *p) const override {
        jit_generator_t::operator()(p);
    }

    status_t create_kernel() override {
        return jit_generator_t::create_kernel();
    }

    XReg reg_param = abi_param1;

    XReg reg_exp_injector_table = x1;
    XReg reg_log_injector_table = x3;
    XReg reg_src = x8;
    XReg reg_diff_src = reg_src;
    XReg reg_dst = x9;
    XReg reg_diff_dst = x14;
    XReg reg_src_spat_offt = x10;
    XReg reg_outer_loop_index = x12;
    XReg reg_tmp = x13;
    XReg reg_dst_spat_offt = x16;
    XReg reg_diff_dst_spat_offt = reg_log_injector_table;
    XReg reg_interim = reg_diff_dst;
    XReg reg_interim_spat_offt = abi_not_param1;
    XReg reg_src_scales = x6;
    XReg reg_dst_scales = x7;

    const PReg injector_mask = p1;
    const PReg injector_tmp = p6;
    const PReg tail_opmask = p2;
    const PReg p_tmp = P_TMP;

    bool is_softmax_ = pd_->is_softmax();
    bool is_logsoftmax_ = pd_->is_logsoftmax();
    bool is_inf_as_zero_
            = pd_->alg_kind() == alg_kind::softmax_accurate_inf_as_zero;
    bool need_src_scale_
            = !pd_->attr()->scales_.has_default_values(DNNL_ARG_SRC);
    bool need_dst_scale_
            = !pd_->attr()->scales_.has_default_values(DNNL_ARG_DST);
    bool need_scratchpad_;

    size_t vlen_ = simd_bytes(isa);
    size_t simd_w_ = 0;
    size_t unroll_regs_ = pd_->is_fwd() ? 16 : 4;

    size_t axis_simd_full_;
    size_t axis_simd_tail_;
    size_t n_loops_;
    size_t loop_tail_;
    size_t src_axis_stride_;
    size_t interim_axis_stride_;
    size_t dst_axis_stride_;
    size_t diff_dst_axis_stride_;

    static constexpr uint32_t data_vreg_start_idx = 8;
    static constexpr uint32_t vtmp_idx = 25;
    static constexpr uint32_t vneg_flt_max_idx = 26;
    static constexpr uint32_t vone_idx = 27;
    static constexpr uint32_t vsum_idx = 28;
    static constexpr uint32_t vmax_idx = 29;
    // vsbr_idx must be not equal to vmax_idx
    static constexpr uint32_t vsbr_idx = vsum_idx;
    static constexpr uint32_t vzero_idx = 30;
    static constexpr uint32_t vsaturation_lbound_idx = 24;
    static constexpr uint32_t vsaturation_ubound_idx = vneg_flt_max_idx;
    static constexpr uint32_t v_tmp0_idx = 31;

    TReg vtmp {vtmp_idx};
    TReg vneg_flt_max {vneg_flt_max_idx};
    TReg vone {vone_idx};
    TReg vsum {vsum_idx};
    TReg vmax {vmax_idx};
    TReg vsbr {vsbr_idx};
    TReg vzero {vzero_idx};
    TReg v_tmp0 {v_tmp0_idx};
    TReg vsaturation_lbound_ {vsaturation_lbound_idx};
    TReg vsaturation_ubound_ {vsaturation_ubound_idx};

    void load_common_params();
    XReg xreg_addr(const XReg &base, const XReg &off = XReg(DUMMY_IDX),
            const int disp = 0);
    XReg src_ptr(size_t offt = 0);
    XReg dst_ptr(size_t offt = 0);
    XReg diff_src_ptr(size_t offt = 0);
    XReg diff_dst_ptr(size_t offt = 0);
    XReg interim_ptr(size_t offt = 0);

    template <typename body_t>
    void axis_loop(body_t body);

    enum class op_t : unsigned { max, sum };
    void get_horizontal_op(const TReg &v, op_t op);
    void clear_tail_lanes(const VReg &vmm);
    void handle_inf_as_zero(const TReg &cleaned_sum, const TReg &original_sum,
            const TReg &tmp_vec);

    void accumulate_vmax();
    void accumulate_vsum();
    void accumulate_vsbr();
    void compute_diff_src();
    void compute_dst();

    void forward();
    void backward();

    void generate() override;

    std::unique_ptr<jit_uni_eltwise_injector_t<isa>> exp_injector_;
    std::unique_ptr<jit_uni_eltwise_injector_t<isa>> log_injector_;

    std::unique_ptr<io::jit_io_helper_t<isa>> io_;
};

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::load_common_params() {
    mov(W_TMP_0, float2int(-FLT_MAX));
    fmov(TReg(vone_idx).s, 1.0);
    dup(TReg(vneg_flt_max_idx).s, W_TMP_0);

#define unpack_param(reg, var) \
    ldr_imm(reg, reg_param, offsetof(call_params_t, var));

    unpack_param(reg_dst, dst);
    if (pd_->is_fwd()) {
        unpack_param(reg_src, src);
    } else {
        unpack_param(reg_diff_src, src);
        unpack_param(reg_diff_dst, diff_dst);
    }
    if (need_scratchpad_) { unpack_param(reg_interim, interim); }
    if (need_src_scale_) { unpack_param(reg_src_scales, src_scales); }
    if (need_dst_scale_) { unpack_param(reg_dst_scales, dst_scales); }
#undef unpack_param
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::xreg_addr(
        const XReg &base, const XReg &off, const int disp) {
    XReg x_addr = base;
    uint32_t offIdx = off.getIdx();

    if (offIdx <= SP_IDX) {
        add(X_DEFAULT_ADDR, base, off);
        x_addr = X_DEFAULT_ADDR;
    }
    if (disp) {
        add_imm(X_DEFAULT_ADDR, x_addr, disp, X_TMP_0);
        x_addr = X_DEFAULT_ADDR;
    }

    return x_addr;
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::src_ptr(size_t offt) {
    return xreg_addr(reg_src, reg_src_spat_offt, offt);
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::dst_ptr(size_t offt) {
    return xreg_addr(reg_dst, reg_dst_spat_offt, offt);
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::diff_src_ptr(size_t offt) {
    return xreg_addr(reg_diff_src, reg_src_spat_offt, offt);
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::diff_dst_ptr(size_t offt) {
    return xreg_addr(reg_diff_dst, reg_diff_dst_spat_offt, offt);
}

template <cpu_isa_t isa>
XReg jit_softmax_dense_kernel_t<isa>::interim_ptr(size_t offt) {
    return xreg_addr(reg_interim, reg_interim_spat_offt, offt);
}

template <cpu_isa_t isa>
template <typename body_t>
void jit_softmax_dense_kernel_t<isa>::axis_loop(body_t body) {
    mov_imm(reg_src_spat_offt, 0); // src/diff_src addr
    mov_imm(reg_dst_spat_offt, 0); // dst addr
    if (need_scratchpad_) mov_imm(reg_interim_spat_offt, 0); // scratch addr
    if (!pd_->is_fwd()) mov_imm(reg_diff_dst_spat_offt, 0); // d_dst addr

    asm_for(reg_outer_loop_index, n_loops_, [&]() {
        body(unroll_regs_, false);
        add_imm(reg_src_spat_offt, reg_src_spat_offt,
                unroll_regs_ * src_axis_stride_, X_TMP_0);
        add_imm(reg_dst_spat_offt, reg_dst_spat_offt,
                unroll_regs_ * dst_axis_stride_, X_TMP_0);
        if (need_scratchpad_)
            add_imm(reg_interim_spat_offt, reg_interim_spat_offt,
                    unroll_regs_ * interim_axis_stride_, X_TMP_0);
        if (!pd_->is_fwd())
            add_imm(reg_diff_dst_spat_offt, reg_diff_dst_spat_offt,
                    unroll_regs_ * diff_dst_axis_stride_, X_TMP_0);
    });

    if (loop_tail_) {
        body(loop_tail_, false);
        add_imm(reg_src_spat_offt, reg_src_spat_offt,
                loop_tail_ * src_axis_stride_, X_TMP_0);
        add_imm(reg_dst_spat_offt, reg_dst_spat_offt,
                loop_tail_ * dst_axis_stride_, X_TMP_0);
        if (need_scratchpad_)
            add_imm(reg_interim_spat_offt, reg_interim_spat_offt,
                    loop_tail_ * interim_axis_stride_, X_TMP_0);
        if (!pd_->is_fwd())
            add_imm(reg_diff_dst_spat_offt, reg_diff_dst_spat_offt,
                    loop_tail_ * diff_dst_axis_stride_, X_TMP_0);
    }

    if (axis_simd_tail_) { body(1, true); }
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::get_horizontal_op(
        const TReg &v, op_t op) {
    if (op == op_t::max) {
        uni_fmaxv(SReg(v.getIdx()), v.s);
    } else if (op == op_t::sum) {
        uni_fadd_reduce(SReg(v.getIdx()), v.s);
    } else {
        assert(!"unknown op");
    }

    dup(v.s, v.s[0]);
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::forward() {
    accumulate_vmax();
    accumulate_vsum();
    compute_dst();
}

template <cpu_isa_t isa>
jit_softmax_dense_kernel_t<isa>::jit_softmax_dense_kernel_t(
        const softmax_pd_t *pd)
    : pd_(pd)
    , src_d_(pd_->is_fwd() ? pd_->src_md() : pd_->diff_src_md())
    , dst_d_(pd_->dst_md())
    , diff_dst_d_(pd_->diff_dst_md())
    , need_scratchpad_(pd_->is_fwd() && dst_d_.data_type() != data_type::f32)
    , vlen_(simd_bytes(isa))
    , simd_w_(vlen_ / sizeof(float))
    , axis_simd_full_(pd_->axis_size() / simd_w_)
    , axis_simd_tail_(pd_->axis_size() % simd_w_)
    , n_loops_(axis_simd_full_ / unroll_regs_)
    , loop_tail_(axis_simd_full_ - n_loops_ * unroll_regs_)
    , src_axis_stride_(simd_w_ * src_d_.data_type_size())
    , interim_axis_stride_(simd_w_ * sizeof(float))
    , dst_axis_stride_(simd_w_ * dst_d_.data_type_size())
    , diff_dst_axis_stride_(
              !pd_->is_fwd() ? simd_w_ * diff_dst_d_.data_type_size() : 0) {

    if (pd_->is_fwd() || is_logsoftmax_) {
        safe_ptr_assign(exp_injector_,
                new jit_uni_eltwise_injector_t<isa>(this, alg_kind::eltwise_exp,
                        0.0f, 0.0f, 1.0f, false, reg_exp_injector_table,
                        injector_mask, injector_tmp));
        exp_injector_->set_input_range(-INFINITY, 0.f);
    }

    if (pd_->is_fwd() && is_logsoftmax_) {
        safe_ptr_assign(log_injector_,
                new jit_uni_eltwise_injector_t<isa>(this, alg_kind::eltwise_log,
                        0.0f, 0.0f, 1.0f, true, reg_log_injector_table,
                        injector_mask, injector_tmp));
    }

    io::tail_conf_t tail_conf_(axis_simd_tail_, tail_opmask);
    io::saturation_conf_t<TReg> sat_conf_(
            vsaturation_lbound_, vsaturation_ubound_);
    safe_ptr_assign(io_,
            new io::jit_io_helper_t<isa>(this, sat_conf_, tail_conf_, X_TMP_0));
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::clear_tail_lanes(const VReg &vmm) {
    const auto vmm_idx = vmm.getIdx();
    assert(isa == asimd);

    // Where possible, take advantage of destructive float moves to clear
    // inactive lanes
    switch (axis_simd_tail_) {
        case 0: break;
        case 1: mov(SReg {vmm_idx}, vmm.s[0]); break;
        case 2: mov(DReg {vmm_idx}, vmm.d[0]); break;
        case 3: mov(vmm.s[3], VReg {vzero_idx}.s[0]); break;
        default: assert(!"unreachable");
    }
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::accumulate_vmax() {
    uni_mov(vmax, vneg_flt_max);

    axis_loop([&](int unroll, bool tail = false) {
        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_src {data_vreg_start_idx + i};
            io_->load(src_d_.data_type(), vreg_tmp_src,
                    src_ptr(src_axis_stride_ * i), tail);

            if (isa == sve) {
                const auto &mask = tail ? tail_opmask : P_ALL_ONE;
                fmax(ZReg {vmax.getIdx()}.s, mask / T_m,
                        ZReg {vreg_tmp_src.getIdx()}.s);
            } else {
                if (tail) {
                    // asimd does not have a predicated fmax so we splice in
                    // -FLT_MAX for our inactive lanes so that they don't
                    // interfere with the fmax calculation.
                    //
                    // E.g for a tail size of three:
                    //
                    //                  splice
                    // [s0, s1, s2, 0]  ------>  [-FLT_MAX, s0, s1, s2]
                    //
                    // This permutes the vector but it doesn't matter since we
                    // do a horizontal reduction at the end.
                    //
                    // In SVE this can be achieved directly with a predicated
                    // fmax.
                    VReg vsrc {vreg_tmp_src.getIdx()};
                    VReg vneg_max {vneg_flt_max_idx};
                    ext(vsrc.b16, vneg_max.b16, vsrc.b16,
                            axis_simd_tail_ * sizeof(float));
                }

                uni_fmax(vmax.s, vmax.s, vreg_tmp_src.s);
            }
        }
    });

    get_horizontal_op(vmax, op_t::max);
}

template <>
void jit_softmax_dense_kernel_t<sve>::handle_inf_as_zero(
        const TReg &cleaned_sum, const TReg &original_sum,
        const TReg &tmp_vec) {
    if (!is_inf_as_zero_) { return; }

    // vmax starts at -FLT_MAX. For an all -inf row it stays there,
    // so every difference is -inf. The exp injector clamps these
    // values and returns tiny positive numbers, leaving a tiny sum.
    // A row with a finite value and no NaN or +inf has a maximum
    // attained by an input, which contributes exp(0) = 1.
    // Clear the reciprocal when the original row sum is below 0.5.
    fdup(tmp_vec.s, 0.5);
    fcmlt(p_tmp.s, P_ALL_ONE / T_z, original_sum.s, tmp_vec.s);
    mov(cleaned_sum.s, p_tmp / T_m, 0);
}

template <>
void jit_softmax_dense_kernel_t<asimd>::handle_inf_as_zero(
        const TReg &reciprocal_sum, const TReg &original_sum,
        const TReg &tmp_vec) {
    if (!is_inf_as_zero_) { return; }
    // Match the all -inf row handling behaviour of sve.
    // fcmgt marks original row sums below 0.5, and bic clears their
    // reciprocals. A NaN sum leaves its reciprocal unchanged.
    fmov(tmp_vec.s, 0.5);
    fcmgt(tmp_vec.s, tmp_vec.s, original_sum.s);
    bic(reciprocal_sum.b, reciprocal_sum.b, tmp_vec.b);
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::accumulate_vsum() {
    io_->init_saturation(dst_d_.data_type());
    uni_clear(vsum);
    uni_clear(vzero);

    axis_loop([&](int unroll, bool tail = false) {
        const int vmm_start = data_vreg_start_idx;
        const int vmm_end = vmm_start + unroll;
        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_src {data_vreg_start_idx + i};

            io_->load(src_d_.data_type(), vreg_tmp_src,
                    src_ptr(src_axis_stride_ * i), tail);

            fsub(vreg_tmp_src.s, vreg_tmp_src.s, vmax.s);

            if (is_logsoftmax_) {
                if (need_scratchpad_) {
                    io_->store(data_type::f32, vreg_tmp_src,
                            interim_ptr(interim_axis_stride_ * i), tail);
                } else {
                    io_->store(dst_d_.data_type(), vreg_tmp_src,
                            dst_ptr(dst_axis_stride_ * i), tail);
                }
            }
        }

        exp_injector_->compute_vector_range(vmm_start, vmm_end);

        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_src {data_vreg_start_idx + i};

            if (isa == sve) {
                const auto &mask = tail ? tail_opmask : P_ALL_ONE;
                ZReg zreg_data {vreg_tmp_src.getIdx()};
                ZReg zreg_sum {vsum_idx};
                fadd(zreg_sum.s, mask / T_m, zreg_data.s);
            } else {
                VReg vreg_data {vreg_tmp_src.getIdx()};
                VReg vreg_sum {vsum_idx};

                // asimd does not have a predicated fadd so clear the tail
                // values before accumulating.
                if (tail) { clear_tail_lanes(vreg_data); }
                fadd(vreg_sum.s, vreg_sum.s, vreg_data.s);
            }

            if (is_softmax_) {
                if (need_scratchpad_) {
                    io_->store(data_type::f32, vreg_tmp_src,
                            interim_ptr(interim_axis_stride_ * i), tail);
                } else {
                    io_->store(dst_d_.data_type(), vreg_tmp_src,
                            dst_ptr(dst_axis_stride_ * i), tail);
                }
            }
        }
    });

    get_horizontal_op(vsum, op_t::sum);

    if (is_softmax_) {
        const auto &v_original_sum = v_tmp0;
        uni_mov(v_original_sum, vsum);
        uni_fdiv(vsum.s, vone.s, vsum.s, vtmp.s, P_ALL_ONE);
        handle_inf_as_zero(vsum, v_original_sum, vtmp);
    } else if (is_logsoftmax_) {
        log_injector_->compute_vector(vsum.getIdx());
    }
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::accumulate_vsbr() {
    uni_clear(vsbr);

    axis_loop([&](int unroll, bool tail = false) {
        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_dst {i * 2U + 1};
            TReg vreg_tmp_diff_dst {i * 2U + 2};
            io_->load(diff_dst_d_.data_type(), vreg_tmp_diff_dst,
                    diff_dst_ptr(diff_dst_axis_stride_ * i), tail);
            if (is_softmax_) {
                io_->load(dst_d_.data_type(), vreg_tmp_dst,
                        dst_ptr(dst_axis_stride_ * i), tail);
                uni_fmul(vreg_tmp_diff_dst.s, vreg_tmp_diff_dst.s,
                        vreg_tmp_dst.s);
            }
            uni_fadd(vsbr.s, vsbr.s, vreg_tmp_diff_dst.s);
        }
    });

    get_horizontal_op(vsbr, op_t::sum);
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::compute_diff_src() {
    axis_loop([&](int unroll, bool tail) {
        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_dst {i * 2 + data_vreg_start_idx};
            TReg vreg_tmp_diff_dst {i * 2 + data_vreg_start_idx + 1};

            io_->load(dst_d_.data_type(), vreg_tmp_dst,
                    dst_ptr(dst_axis_stride_ * i), tail);

            io_->load(diff_dst_d_.data_type(), vreg_tmp_diff_dst,
                    diff_dst_ptr(diff_dst_axis_stride_ * i), tail);

            if (is_softmax_) {
                uni_fsub(vreg_tmp_diff_dst.s, vreg_tmp_diff_dst.s, vsbr.s);
                uni_fmul(vreg_tmp_diff_dst.s, vreg_tmp_dst.s,
                        vreg_tmp_diff_dst.s);
            } else if (is_logsoftmax_) {
                exp_injector_->compute_vector(vreg_tmp_dst.getIdx());
                uni_fmls(vreg_tmp_diff_dst.s, vreg_tmp_dst.s, vsbr.s);
            }

            io_->store(src_d_.data_type(), vreg_tmp_diff_dst,
                    diff_src_ptr(src_axis_stride_ * i), tail);
        }
    });
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::backward() {
    accumulate_vsbr();
    compute_diff_src();
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::generate() {
    preamble();

    load_common_params();
    if (exp_injector_) exp_injector_->load_table_addr();
    if (log_injector_) log_injector_->load_table_addr();

    // Only init tail for now. Saturation registers are still needed for max
    // accumulation
    if (axis_simd_tail_) io_->init_tail();

    if (pd_->is_fwd())
        forward();
    else
        backward();

    postamble();

    if (exp_injector_) { exp_injector_->prepare_table(); }
    if (log_injector_) { log_injector_->prepare_table(); }
}

template <cpu_isa_t isa>
void jit_softmax_dense_kernel_t<isa>::compute_dst() {
    axis_loop([&](int unroll, bool tail) {
        for (int i = 0; i < unroll; i++) {
            TReg vreg_tmp_src {data_vreg_start_idx + i};
            if (need_scratchpad_) {
                io_->load(data_type::f32, vreg_tmp_src,
                        interim_ptr(interim_axis_stride_ * i), tail);
            } else {
                io_->load(dst_d_.data_type(), vreg_tmp_src,
                        dst_ptr(dst_axis_stride_ * i), tail);
            }
            if (is_softmax_) {
                uni_fmul(vreg_tmp_src.s, vreg_tmp_src.s, vsum.s);
            } else if (is_logsoftmax_) {
                uni_fsub(vreg_tmp_src.s, vreg_tmp_src.s, vsum.s);
            }

            if (need_src_scale_) {
                const auto &v_src_scale = vmax;
                io_->broadcast_load(
                        data_type::f32, v_src_scale, reg_src_scales);
                uni_fmul(vreg_tmp_src.s, vreg_tmp_src.s, v_src_scale.s);
            }

            if (need_dst_scale_) {
                const auto &v_dst_scale = vmax;
                io_->broadcast_load(
                        data_type::f32, v_dst_scale, reg_dst_scales);
                uni_fmul(vreg_tmp_src.s, vreg_tmp_src.s, v_dst_scale.s);
            }

            io_->store(dst_d_.data_type(), vreg_tmp_src,
                    dst_ptr(dst_axis_stride_ * i), tail);
        }
    });
}

std::unique_ptr<kernel_t> kernel_t::create(
        cpu_isa_t isa, const softmax_pd_t *pd) {
    switch (isa) {
        case sve:
            return utils::make_unique<jit_softmax_dense_kernel_t<sve>>(pd);
        case asimd:
            return utils::make_unique<jit_softmax_dense_kernel_t<asimd>>(pd);
        default: assert(!"unsupported isa"); return nullptr;
    }
}
} // namespace softmax_impl

jit_uni_softmax_fwd_t::jit_uni_softmax_fwd_t(const pd_t *apd)
    : primitive_t(apd)
    , softmax_kernel_(softmax_impl::kernel_t::create(pd()->isa, pd())) {}

jit_uni_softmax_fwd_t::~jit_uni_softmax_fwd_t() = default;

status_t jit_uni_softmax_fwd_t::init(engine_t *engine) {
    return softmax_kernel_->create_kernel();
}

status_t jit_uni_softmax_fwd_t::execute(const exec_ctx_t &ctx) const {
    const auto src = CTX_IN_MEM(const char *, DNNL_ARG_SRC);
    auto dst = CTX_OUT_MEM(char *, DNNL_ARG_DST);
    auto scratchpad_ptr = ctx.get_scratchpad_grantor().template get<char>(
            memory_tracking::names::key_softmax_interim_store);

    DEFINE_ARG_SCALES_BUFFER(src_scales, DNNL_ARG_SRC);
    DEFINE_ARG_SCALES_BUFFER(dst_scales, DNNL_ARG_DST);

    const memory_desc_wrapper src_d(pd()->src_md());
    const memory_desc_wrapper dst_d(pd()->dst_md());
    const auto src_data_type_size = src_d.data_type_size();
    const auto dst_data_type_size = dst_d.data_type_size();

    const auto process_n_elems = pd()->axis_size();
    const auto outer_size = src_d.nelems() / pd()->axis_size();
    const auto outer_stride = pd()->axis_size();

    const int nthr = pd()->nthr;

    parallel_nd_ext(nthr, outer_size,
            [= COMPAT_THIS_CAPTURE](int ithr, int, dim_t outer_idx) {
        dim_t offset = outer_idx * outer_stride;
        const char *src_ptr = src + offset * src_data_type_size;
        char *dst_ptr = dst + offset * dst_data_type_size;
        char *interim_ptr = scratchpad_ptr
                ? scratchpad_ptr + ithr * process_n_elems * sizeof(float)
                : nullptr;
        softmax_impl::kernel_t::call_params_t kernel_params;
        kernel_params.src = src_ptr;
        kernel_params.dst = dst_ptr;
        kernel_params.interim = interim_ptr;
        kernel_params.src_scales = src_scales;
        kernel_params.dst_scales = dst_scales;
        softmax_kernel_->execute(&kernel_params);
    });

    return status::success;
}

jit_uni_softmax_bwd_t::jit_uni_softmax_bwd_t(const pd_t *apd)
    : primitive_t(apd)
    , softmax_kernel_(softmax_impl::kernel_t::create(pd()->isa, pd())) {}

jit_uni_softmax_bwd_t::~jit_uni_softmax_bwd_t() = default;

status_t jit_uni_softmax_bwd_t::init(engine_t *engine) {
    return softmax_kernel_->create_kernel();
}

status_t jit_uni_softmax_bwd_t::execute(const exec_ctx_t &ctx) const {
    auto dst = CTX_IN_MEM(const char *, DNNL_ARG_DST);
    auto diff_dst = CTX_IN_MEM(const char *, DNNL_ARG_DIFF_DST);
    auto diff_src = CTX_OUT_MEM(char *, DNNL_ARG_DIFF_SRC);

    const memory_desc_wrapper dst_d(pd()->dst_md());
    const memory_desc_wrapper diff_dst_d(pd()->diff_dst_md());
    const memory_desc_wrapper diff_src_d(pd()->diff_src_md());
    const auto dst_data_type_size = dst_d.data_type_size();
    const auto diff_dst_data_type_size = diff_dst_d.data_type_size();
    const auto diff_src_data_type_size = diff_src_d.data_type_size();

    const auto outer_stride = pd()->axis_size();
    const auto outer_size = dst_d.nelems() / outer_stride;

    parallel_nd(outer_size, [= COMPAT_THIS_CAPTURE](dim_t outer_idx) {
        dim_t offset = (outer_idx * outer_stride);
        char *diff_src_ptr = diff_src + offset * diff_src_data_type_size;
        const char *dst_ptr = dst + offset * dst_data_type_size;
        const char *diff_dst_ptr = diff_dst + offset * diff_dst_data_type_size;
        softmax_impl::kernel_t::call_params_t kernel_params;
        kernel_params.src = diff_src_ptr;
        kernel_params.dst = dst_ptr;
        kernel_params.diff_dst = diff_dst_ptr;
        softmax_kernel_->execute(&kernel_params);
    });

    return status::success;
}

} // namespace aarch64
} // namespace cpu
} // namespace impl
} // namespace dnnl
