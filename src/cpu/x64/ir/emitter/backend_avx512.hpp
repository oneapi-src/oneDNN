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

#ifndef CPU_X64_IR_EMITTER_BACKEND_AVX512_HPP
#define CPU_X64_IR_EMITTER_BACKEND_AVX512_HPP

// AVX-512 backend for the emitter (see `emit()` in `emitter.cpp`).
//
// This backend contains every vector and mask instruction for one ISA family
// and covers all AVX-512 extensions (avx512_core, avx512_core_bf16,
// avx512_core_fp16, and so on). The generic emitter iterates over the IR and
// resolves each virtual register to a physical register index. The backend is
// the only code on this path that constructs Xbyak `Zmm` and `Opmask`
// registers, so each operation builds its own registers from the indices it is
// given.
//
// A mask is a k-register, and a masked access is an EVEX write mask on the
// access instruction itself rather than a separate instruction. A mask
// therefore allocates from a register file of its own (see
// `make_reg_config()`).

#include <bitset>
#include <cassert>

#include "common/c_types_map.hpp"
#include "common/utils.hpp"
#include "cpu/x64/ir/emitter/emitter.hpp"
#include "cpu/x64/jit_generator.hpp"
#include "cpu/x64/utils/jit_regops.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace ir {

struct avx512_backend_t {
    avx512_backend_t(jit_generator_t &gen, cpu_isa_t isa)
        : gen_(gen), isa(isa) {}

    jit_generator_t &gen() { return gen_; }

    // Plain vector ops.
    void vzero(int d) { // dst = 0
        gen().vpxord(Xbyak::Zmm(d), Xbyak::Zmm(d), Xbyak::Zmm(d));
    }

    // Move a whole register to or from memory as it is. The emitter uses this
    // for spill slots, where the bytes come back exactly as they went out, so
    // there is no data type and never a conversion.
    void vload_raw(int d, int base, dim_t disp) { // dst = [base + disp]
        gen().vmovups(Xbyak::Zmm(d), gen().ptr[Xbyak::Reg64(base) + (int)disp]);
    }

    void vstore_raw(int base, dim_t disp, int s) { // [base + disp] = src
        gen().vmovups(gen().ptr[Xbyak::Reg64(base) + (int)disp], Xbyak::Zmm(s));
    }

    // Load a full vector. The pair of data types selects the form:
    //   f32  -> f32   plain move
    //   bf16 -> bf16  plain move
    //   bf16 -> f32   half a register read and widened
    //   f16  -> f32   half a register read and widened
    // With `read_shared`, f32 -> f32 uses `vmovrsd` where the ISA has MOVRS.
    void vload(int d, int base, dim_t disp, data_type_t mem_dt,
            data_type_t reg_dt, mem_hint_t hint) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        const bool read_shared
                = (hint & mem_hint_t::read_shared) != mem_hint_t::none;
        const bool use_movrs = read_shared && isa_has_movrs(isa);

        if (mem_dt == data_type::f32 && reg_dt == data_type::f32 && use_movrs) {
            gen().vmovrsd(Xbyak::Zmm(d), addr);
        } else if (mem_dt == reg_dt
                && utils::one_of(reg_dt, data_type::f32, data_type::bf16)) {
            gen().vmovups(Xbyak::Zmm(d), addr);
        } else if (mem_dt == data_type::bf16 && reg_dt == data_type::f32) {
            gen().vpmovzxwd(Xbyak::Zmm(d), addr);
            gen().vpslld(Xbyak::Zmm(d), Xbyak::Zmm(d), 16);
        } else if (mem_dt == data_type::f16 && reg_dt == data_type::f32) {
            gen().vcvtph2ps(Xbyak::Zmm(d), addr);
        } else {
            JIT_ASSERT(!"vload: dtype not implemented");
        }
    }

    // Store a full vector. The pair of data types selects the form:
    //   f32 -> f32   plain move
    //   f32 -> bf16  converted into a register of `unused_regs`, then half a
    //   f32 -> f16   register written
    // The conversion cannot write `s`, since the store leaves it unchanged.
    void vstore(int base, dim_t disp, int s, data_type_t mem_dt,
            data_type_t reg_dt, std::bitset<32> unused_regs) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vmovups(addr, Xbyak::Zmm(s));
        } else if (is_narrowing(mem_dt, reg_dt)) {
            gen().vmovdqu16(addr, narrow(s, mem_dt, unused_regs));
        } else {
            JIT_ASSERT(!"vstore: dtype not implemented");
        }
    }

    // Load one element and zero the rest of `dst`. A bf16 or f16 element is
    // widened to f32. The 16-bit element is inserted into a zeroed register so
    // that only that element is read from memory.
    void vload_scalar(int d, int base, dim_t disp, data_type_t mem_dt,
            data_type_t reg_dt) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        const Xbyak::Xmm x(d);
        if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vmovss(x, addr);
        } else if (mem_dt == data_type::bf16 && reg_dt == data_type::f32) {
            gen().vpxord(x, x, x);
            gen().vpinsrw(x, x, addr, 0);
            gen().vpslld(x, x, 16);
        } else if (mem_dt == data_type::f16 && reg_dt == data_type::f32) {
            gen().vpxord(x, x, x);
            gen().vpinsrw(x, x, addr, 0);
            gen().vcvtph2ps(x, x);
        } else {
            JIT_ASSERT(!"vload_scalar: dtype not implemented");
        }
    }

    // Store element 0 of `src`. The forms and `unused_regs` are as for
    // `vstore`; a narrowing form writes the first 16-bit element of the
    // converted register.
    void vstore_scalar(int base, dim_t disp, int s, data_type_t mem_dt,
            data_type_t reg_dt, std::bitset<32> unused_regs) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vmovss(addr, Xbyak::Xmm(s));
        } else if (is_narrowing(mem_dt, reg_dt)) {
            const Xbyak::Xmm cvt(narrow(s, mem_dt, unused_regs).getIdx());
            gen().vpextrw(addr, cvt, 0);
        } else {
            JIT_ASSERT(!"vstore_scalar: dtype not implemented");
        }
    }

    // Load one element and replicate it across `dst`. A bf16 or f16 element is
    // widened to f32.
    void vload_bcast(int d, int base, dim_t disp, data_type_t mem_dt,
            data_type_t reg_dt) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vbroadcastss(Xbyak::Zmm(d), addr);
        } else if (mem_dt == data_type::bf16 && reg_dt == data_type::f32) {
            gen().vpbroadcastw(Xbyak::Zmm(d), addr);
            gen().vpslld(Xbyak::Zmm(d), Xbyak::Zmm(d), 16);
        } else if (mem_dt == data_type::f16 && reg_dt == data_type::f32) {
            gen().vpbroadcastw(Xbyak::Ymm(d), addr);
            gen().vcvtph2ps(Xbyak::Zmm(d), Xbyak::Ymm(d));
        } else {
            JIT_ASSERT(!"vload_bcast: dtype not implemented");
        }
    }

    void vadd(int d, int s, data_type_t dt) { // dst += s0
        if (dt == data_type::f32)
            gen().vaddps(Xbyak::Zmm(d), Xbyak::Zmm(d), Xbyak::Zmm(s));
        else { JIT_ASSERT(!"vadd: dtype not implemented"); }
    }

    void vmul(int d, int s, data_type_t dt) { // dst *= s0
        if (dt == data_type::f32)
            gen().vmulps(Xbyak::Zmm(d), Xbyak::Zmm(d), Xbyak::Zmm(s));
        else { JIT_ASSERT(!"vmul: dtype not implemented"); }
    }

    // dst += a * b. The multiplicand dtype `src_dt` selects the instruction.
    // The accumulator (dst) is always f32. An f16 multiplicand, and a bf16 one
    // that is not consumed by `vdpbf16ps`, arrives here as f32, widened by the
    // load (see `vload`).
    void vdot(int d, int a, int b, data_type_t src_dt) {
        if (src_dt == data_type::f32) {
            gen().vfmadd231ps(Xbyak::Zmm(d), Xbyak::Zmm(a), Xbyak::Zmm(b));
        } else if (src_dt == data_type::bf16) {
            JIT_ASSERT(is_superset(isa, avx512_core_bf16)
                    && "vdot: bf16 needs avx512_core_bf16");
            gen().vdpbf16ps(Xbyak::Zmm(d), Xbyak::Zmm(a), Xbyak::Zmm(b));
        } else {
            JIT_ASSERT(!"vdot: dtype not implemented");
        }
    }

    void vhreduce(int d, int ws, data_type_t dt) {
        if (dt == data_type::f32)
            regops::horizontal_add_ps(&gen(), Xbyak::Zmm(d), Xbyak::Zmm(ws));
        else { JIT_ASSERT(!"vhreduce: dtype not implemented"); }
    }

    // Masked vector ops.
    //
    // The allocator never spills a k-register (see `make_reg_config()`), so a
    // spilled mask means the kernel needs more masks than the k-register file
    // has. This could be enabled, but none of the existing kernels runs out of
    // k-registers, so it remains disabled as a guardrail during the migration.
    void load_mask_raw(int /*d*/, int /*base*/, dim_t /*disp*/) {
        JIT_ASSERT(!"load_mask_raw: k-registers are not spillable");
    }

    void store_mask_raw(int /*base*/, dim_t /*disp*/, int /*s*/) {
        JIT_ASSERT(!"store_mask_raw: k-registers are not spillable");
    }

    // Create a mask with `n_elems` active elements. The mask is built inside
    // the k-register file: `kxnorq` sets all 64 bits and `kshiftrq` keeps the
    // low `n_elems` of them. The alternative, `kmov` from an immediate in a
    // gpr, would need a gpr the operation does not have. `data` is unused,
    // since nothing is loaded from memory.
    //
    // The number of active bits is `n_elems` for every element size. A widening
    // load preserves the element count, so a narrower element type changes what
    // one bit masks, not how many bits are set (see `vload_masked`).
    void set_mask_imm(int d, int n_elems, data_section_t & /*data*/) {
        assert(n_elems > 0 && n_elems < 64);
        const Xbyak::Opmask k(d);
        gen().kxnorq(k, k, k);
        gen().kshiftrq(k, k, (uint8_t)(64 - n_elems));
    }

    // Load the elements selected by `mask` and zero the rest of `dst` (`T_z`).
    // An inactive element has to read as zero, or a tail iteration would
    // accumulate whatever the register happened to hold into the dot product.
    // The mask counts elements of `mem_dt`, so a converting form masks the
    // narrow read and widens what is left. The hint works as for `vload`.
    void vload_masked(int d, int base, dim_t disp, int mask, data_type_t mem_dt,
            data_type_t reg_dt, mem_hint_t hint) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        const Xbyak::Opmask k(mask);
        const bool read_shared
                = (hint & mem_hint_t::read_shared) != mem_hint_t::none;
        const bool use_movrs = read_shared && isa_has_movrs(isa);

        if (mem_dt == data_type::f32 && reg_dt == data_type::f32 && use_movrs) {
            gen().vmovrsd(Xbyak::Zmm(d) | k | gen().T_z, addr);
        } else if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vmovups(Xbyak::Zmm(d) | k | gen().T_z, addr);
        } else if (mem_dt == data_type::bf16 && reg_dt == data_type::bf16) {
            gen().vmovdqu16(Xbyak::Zmm(d) | k | gen().T_z, addr);
        } else if (mem_dt == data_type::bf16 && reg_dt == data_type::f32) {
            gen().vpmovzxwd(Xbyak::Zmm(d) | k | gen().T_z, addr);
            gen().vpslld(Xbyak::Zmm(d), Xbyak::Zmm(d), 16);
        } else if (mem_dt == data_type::f16 && reg_dt == data_type::f32) {
            gen().vmovdqu16(Xbyak::Ymm(d) | k | gen().T_z, addr);
            gen().vcvtph2ps(Xbyak::Zmm(d), Xbyak::Ymm(d));
        } else {
            JIT_ASSERT(!"vload_masked: dtype not implemented");
        }
    }

    // Store the elements of `src` selected by `mask`. There is no `T_z` here,
    // since masking a store is already a merge into memory. The forms and
    // `unused_regs` are as for `vstore`. The mask counts elements of `mem_dt`,
    // so a narrowing form converts first and masks the narrow write.
    void vstore_masked(int base, dim_t disp, int s, int mask,
            data_type_t mem_dt, data_type_t reg_dt,
            std::bitset<32> unused_regs) {
        const auto addr = gen().ptr[Xbyak::Reg64(base) + (int)disp];
        const Xbyak::Opmask k(mask);

        if (mem_dt == data_type::f32 && reg_dt == data_type::f32) {
            gen().vmovups(addr | k, Xbyak::Zmm(s));
        } else if (is_narrowing(mem_dt, reg_dt)) {
            gen().vmovdqu16(addr | k, narrow(s, mem_dt, unused_regs));
        } else {
            JIT_ASSERT(!"vstore_masked: dtype not implemented");
        }
    }

private:
    // Whether a store of a `reg_dt` vreg into `mem_dt` memory narrows f32 to a
    // 16-bit float.
    static bool is_narrowing(data_type_t mem_dt, data_type_t reg_dt) {
        return reg_dt == data_type::f32
                && utils::one_of(mem_dt, data_type::bf16, data_type::f16);
    }

    // Narrow the f32 elements of `s` to `dt` into the lowest register of
    // `unused_regs` and return its low half. The source is left as it is.
    // bf16 needs avx512_core_bf16, since the IR emulates nothing.
    Xbyak::Ymm narrow(int s, data_type_t dt, std::bitset<32> unused_regs) {
        const Xbyak::Ymm cvt(lowest_unused_reg(unused_regs));
        if (dt == data_type::bf16) {
            JIT_ASSERT_RET(is_superset(isa, avx512_core_bf16)
                            && "narrowing store: bf16 needs avx512_core_bf16",
                    cvt);
            gen().vcvtneps2bf16(cvt, Xbyak::Zmm(s));
        } else {
            gen().vcvtps2ph(cvt, Xbyak::Zmm(s), jit_generator_t::_op_mxcsr);
        }
        return cvt;
    }
    // Returns the lowest register of `unused_regs`. An empty set fails the
    // kernel, since the allocator does not spill to leave a register unused.
    int lowest_unused_reg(std::bitset<32> unused_regs) {
        JIT_ASSERT_RET(unused_regs.any() && "lowest_unused_reg: empty set", 0);
        int r = 0;
        while (!unused_regs.test(r))
            r++;
        return r;
    }

    // The backend is used during the emitter step, which is called from an
    // IR-based kernel during kernel generation. The kernel owns `gen_`.
    jit_generator_t &gen_;

    // ISA is used to dispatch ISA-specific instructions (e.g. on
    // avx512_core_bf16).
    cpu_isa_t isa;
};

} // namespace ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
