/*******************************************************************************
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

#include <algorithm>
#include <cassert>

#include "common/memory_desc_wrapper.hpp"

#include "cpu/x64/injectors/jit_uni_postops_injector.hpp"
#include "cpu/x64/ir/postops_injector.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace ir {

template <typename Vmm>
using injector_t = injector::jit_uni_postops_injector_t<Vmm>;

namespace {

// Without an exact tail, the injector applies a scalar right-hand side to every
// element of an accumulator, even past the tail of a partial one. So
// `preload_inject_postops_rhs()` can load each argument once for all
// operations.
constexpr bool use_exact_tail_scalar_bcast = false;

// Create an injector and return it type-erased. The ISA it generates for comes
// from the host generator.
template <typename Vmm>
std::shared_ptr<void> create_injector(jit_generator_t &gen,
        const post_ops_t &post_ops, const binary_injector::static_params_t &bsp,
        const eltwise_injector::static_params_t &esp) {
    return std::make_shared<injector_t<Vmm>>(
            &gen, post_ops, bsp, esp, /* inject_sum = */ true);
}

template <typename Vmm>
injector_t<Vmm> *cast2tgt(void *injector) {
    return static_cast<injector_t<Vmm> *>(injector);
}

// Returns true if `phys` is empty or has one entry for each argument of a chain
// with the argument types `dts` (`get_preloadable_rhs_arg_dts()`), with a
// register only where `dts` holds a type. `preload_inject_postops_rhs()`
// returns such a list.
bool matches_preloadable_rhs(
        const std::vector<int> &phys, const std::vector<data_type_t> &dts) {
    if (phys.empty()) return true;
    if (phys.size() != dts.size()) return false;
    for (size_t i = 0; i < phys.size(); i++) {
        if (phys[i] >= 0 && dts[i] == data_type::undef) return false;
    }
    return true;
}

} // namespace

int n_inject_postops_workspace_vecs(cpu_isa_t isa, const post_ops_t &post_ops) {
    // The eltwise static params of `postops_injector_t` keep the default
    // `is_fwd`, true.
    return injector::aux_vec_count(
            post_ops, isa, /*is_fwd=*/true, injector::aux_vecs_t::all);
}

std::vector<vreg_t> preload_inject_postops_rhs(
        ir_t &ir, const postops_config_t &cfg, int max_regs) {
    static_assert(!use_exact_tail_scalar_bcast,
            "an exact tail makes the injector read every argument itself");
    assert(cfg.post_ops && cfg.dst_md);

    const std::vector<data_type_t> dts
            = binary_injector::get_preloadable_rhs_arg_dts(*cfg.post_ops,
                    memory_desc_wrapper(*cfg.dst_md), cfg.bcast_set);
    const bool any_preloadable = std::any_of(dts.begin(), dts.end(),
            [](data_type_t dt) { return dt != data_type::undef; });
    if (max_regs <= 0 || !any_preloadable) return {};

    // The argument array holds a pointer to each argument.
    const vreg_t args = ir.new_gpr();
    ir.load_param(args, cfg.rhs_arg_offset);

    std::vector<vreg_t> rhs(dts.size(), vreg_t::none);
    int n_loaded = 0;
    for (size_t i = 0; i < dts.size() && n_loaded < max_regs; i++) {
        if (dts[i] == data_type::undef) continue;

        const vreg_t ptr = ir.new_gpr();
        ir.load(ptr, args, (dim_t)(i * sizeof(const void *)));
        rhs[i] = ir.new_vec(data_type::f32);
        ir.vload_bcast(rhs[i], ptr, 0, dts[i]);
        n_loaded++;
    }
    return rhs;
}

postops_injector_t::postops_injector_t(jit_generator_t &gen, cpu_isa_t isa,
        const post_ops_t &post_ops, const memory_desc_t &dst_md,
        const bcast_set_t &bcast_set, const Xbyak::Reg64 &param_reg,
        int rhs_arg_offset, dim_t dst_orig_off, int tail_elems,
        int eltwise_opmask, int binary_tail_opmask)
    : is_zmm_(is_superset(isa, avx512_core))
    , tail_elems_(tail_elems)
    , binary_tail_opmask_(binary_tail_opmask) {
    const memory_desc_wrapper dst_d(dst_md);

    // The eltwise injector overwrites its mask and the binary injector reads
    // its own across the same call, so sharing one register would destroy the
    // tail pattern.
    JIT_ASSERT(eltwise_opmask != binary_tail_opmask
            && "postops_injector: eltwise and binary opmask must differ");
    // `init()` builds the tail pattern with a 64-bit shift.
    JIT_ASSERT(tail_elems < 64 && "postops_injector: tail is too wide");

    // The injector preserves the state of the gpr and vec registers it borrows.
    static constexpr bool preserve_gpr = true;
    static constexpr bool preserve_vmm = true;

    const size_t rhs_dt_helper_vmm_idx = 0;

    // Right-hand-side argument config, used by binary post-ops and, for the
    // load path only, by sum. Eltwise does not use it.
    // `rhs_arg_offset` locates the argument pointer array in the parameter
    // struct. `dst_orig_off` locates the destination origin, used to turn an
    // accumulator address into its destination position. `tail_elems` is the
    // element count a partial load reads, as an integer on avx2 and through
    // `binary_tail_opmask` on avx512.
    const binary_injector::rhs_arg_static_params_t rhs_sp {
            rhs_dt_helper_vmm_idx, gen.r14, gen.r15, gen.r13, preserve_gpr,
            preserve_vmm, rhs_arg_offset, dst_orig_off, dst_d, tail_elems,
            Xbyak::Opmask(binary_tail_opmask), use_exact_tail_scalar_bcast};

    const binary_injector::static_params_t bsp {param_reg, bcast_set, rhs_sp};

    // Everything but the mask keeps the eltwise injector's own defaults. The
    // mask has to be named because its default, `k1`, is a register the IR
    // allocator hands out.
    const eltwise_injector::static_params_t esp {/*save_state=*/true,
            /*p_table=*/Xbyak::Reg64(Xbyak::Operand::RAX),
            Xbyak::Opmask(eltwise_opmask)};

    injector_ = is_zmm_ ? create_injector<Xbyak::Zmm>(gen, post_ops, bsp, esp)
                        : create_injector<Xbyak::Ymm>(gen, post_ops, bsp, esp);
    assert(injector_ && "ir post-ops injector creation failed");

    with_eltwise_ = post_ops.find(primitive_kind::eltwise) != -1;
    with_sum_ = post_ops.find(primitive_kind::sum) != -1;
    // Prelu is injected through the binary injector and needs the same
    // right-hand-side arguments, so treat it like a binary post-op. The sum
    // reads the previous destination value through those same arguments.
    needs_rhs_args_ = post_ops.find(primitive_kind::binary) != -1
            || post_ops.find(primitive_kind::prelu) != -1 || with_sum_;
    preloadable_rhs_arg_dts_ = binary_injector::get_preloadable_rhs_arg_dts(
            post_ops, dst_d, bcast_set);
}

void postops_injector_t::init(jit_generator_t &gen) const {
    // The tail opmask is read only by the binary injector. An eltwise-only
    // chain never reaches it, and on avx2* the tail is an integer inside the
    // injector, so neither case has anything to set up.
    if (!is_zmm_ || !needs_rhs_args_ || tail_elems_ <= 0) return;

    // `kxnorq` sets all 64 bits and `kshiftrq` keeps the low `tail_elems_` of
    // them. Building the mask in the k-register file needs no gpr.
    const Xbyak::Opmask k(binary_tail_opmask_);
    gen.kxnorq(k, k, k);
    gen.kshiftrq(k, k, (uint8_t)(64 - tail_elems_));
}

void postops_injector_t::inject(const std::vector<int> &acc_phys, int base_phys,
        const std::vector<dim_t> &out_byte_off, int n_elems,
        const std::vector<int> &preloaded_rhs_phys,
        const std::vector<int> &workspace_phys) {
    // The binary injector uses each register of `preloaded_rhs_phys` for the
    // argument at its position, even where that argument has to be read from
    // memory.
    JIT_ASSERT(matches_preloadable_rhs(
                       preloaded_rhs_phys, preloadable_rhs_arg_dts_)
            && "inject_postops: preloaded arguments do not match the chain");

    injector_utils::vmm_index_set_t vmm_idxs;
    for (int idx : acc_phys)
        vmm_idxs.insert(idx);

    // The post-ops injector checks their count and that no accumulator or
    // argument is among them.
    const injector_utils::vmm_index_set_t vmm_aux_indices(
            workspace_phys.begin(), workspace_phys.end());

    if (!needs_rhs_args_) {
        // Chains without a binary, prelu or sum post-op have nothing to address
        // relative to the destination and no right-hand-side argument.
        const binary_injector::rhs_arg_dynamic_params_t no_rhs_args;
        if (is_zmm_)
            cast2tgt<Xbyak::Zmm>(injector_.get())
                    ->compute_vector_range(
                            vmm_idxs, no_rhs_args, vmm_aux_indices);
        else
            cast2tgt<Xbyak::Ymm>(injector_.get())
                    ->compute_vector_range(
                            vmm_idxs, no_rhs_args, vmm_aux_indices);
        return;
    }

    // An accumulator holding the tail count has fewer valid elements than a
    // full vector, so a right-hand-side load has to stop at that count to stay
    // in bounds. `init()` has put that pattern in the tail opmask.
    const bool is_tail = tail_elems_ > 0 && n_elems == tail_elems_;

    // Map each accumulator to its destination address. A binary post-op uses it
    // to locate the corresponding right-hand-side slice, and the sum operation
    // uses it to access the previous destination value.
    binary_injector::rhs_arg_dynamic_params_t rhs_args;
    const Xbyak::Reg64 out_reg(base_phys);
    for (size_t i = 0; i < acc_phys.size(); i++) {
        rhs_args.vmm_idx_to_out_reg.emplace(acc_phys[i], out_reg);
        rhs_args.vmm_idx_to_out_elem_off_val.emplace(
                acc_phys[i], (size_t)out_byte_off[i]);
        if (is_tail) rhs_args.vmm_tail_idx_.emplace(acc_phys[i]);
    }

    // The injector reads the arguments `preload_inject_postops_rhs()` loaded
    // from their registers, keyed by their position in the argument array.
    for (size_t i = 0; i < preloaded_rhs_phys.size(); i++) {
        if (preloaded_rhs_phys[i] >= 0)
            rhs_args.preloaded_rhs.emplace((int)i, preloaded_rhs_phys[i]);
    }

    if (is_zmm_)
        cast2tgt<Xbyak::Zmm>(injector_.get())
                ->compute_vector_range(vmm_idxs, rhs_args, vmm_aux_indices);
    else
        cast2tgt<Xbyak::Ymm>(injector_.get())
                ->compute_vector_range(vmm_idxs, rhs_args, vmm_aux_indices);
}

void postops_injector_t::maybe_prepare_table() {
    // The constant table is needed for eltwise and sum.
    if (!with_eltwise_ && !with_sum_) return;

    const bool generate = true;
    if (is_zmm_)
        cast2tgt<Xbyak::Zmm>(injector_.get())->prepare_table(generate);
    else
        cast2tgt<Xbyak::Ymm>(injector_.get())->prepare_table(generate);
}

} // namespace ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
