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

#ifndef CPU_X64_IR_CODEGEN_HPP
#define CPU_X64_IR_CODEGEN_HPP

#include "cpu/x64/ir/ir.hpp"
#include "cpu/x64/ir/postops_injector.hpp"
#include "cpu/x64/ir/reg_config.hpp"
#include "cpu/x64/jit_generator.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace ir {

// The per-kernel inputs of `generate_kernel()`. The ISA is not one of them,
// because `generate_kernel()` takes it from the generator.
//
//   postops - inputs of the post-ops injector
//   tiles   - tile configuration the kernel runs with. Tile vregs allocate
//             from the tiles it configures.
struct codegen_config_t {
    postops_config_t postops;
    tile_config_t tiles;
};

// Generates the complete kernel for `ir` into `gen`.
//
// The stages run in this order:
//   1. register configuration
//   2. register allocation
//   3. ABI preamble and spill-frame reservation
//   4. lowering (see `emit()`)
//   5. spill-frame teardown and ABI postamble
//   6. static data, then the post-ops constant table
//
// The register configuration, emitter, and post-ops injector all take the ISA
// from `gen.max_cpu_isa()`. The kernel argument pointer is `abi_param1`.
//
// The post-ops injector is created only when `cfg.postops.post_ops` is set. A
// tile configuration needs an ISA with tile registers (`amx_tile`) and has at
// most as many tiles as the target palette.
void generate_kernel(
        jit_generator_t &gen, const ir_t &ir, const codegen_config_t &cfg = {});

} // namespace ir
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl

#endif
