/*******************************************************************************
* Copyright 2023 Intel Corporation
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

#include "gpu/intel/lnorm/reusable_vectorized.hpp"

#include "common/c_types_map.hpp"
#include "common/memory_storage.hpp"
#include "common/memory_tracking.hpp"
#include "common/utils.hpp"
#include "gpu/intel/compute/dispatch_reusable.hpp"
#include "gpu/intel/compute/kernel_arg_list.hpp"
#include "gpu/intel/compute/utils.hpp"
#include "gpu/intel/lnorm/utils.hpp"
#include "gpu/intel/primitive_conf.hpp"

#include <vector>

using std::vector;

namespace dnnl {
namespace impl {
namespace gpu {
namespace intel {
namespace lnorm {

DEFINE_PD_CREATE(reusable_vectorized_fwd_t::pd_t)

using namespace dnnl::impl::gpu::intel::compute;

bool is_sg_and_vector_size_compatible(
        const engine_t *engine, int sg_size, int vector_size) {
    // Check if subgroup size is supported
    if (!engine->mayiuse_sub_group(sg_size)) return false;

    // Check if subgroup size is supported for block reads and writes
    if (!engine->mayiuse_block_reads_writes_with_sub_group(sg_size))
        return false;

    return true;
}

bool is_sg_stride_compatible(int norm_axis, int sg_stride) {
    // Check if norm_axis size is less than the number of elements read by the subgroup
    if (norm_axis < sg_stride) return false;

    // Check if norm_axis is a multiple of the subgroup size and vector size
    if (norm_axis % sg_stride != 0) return false;

    return true;
}

static status_t init_conf_common(const pd_t *pd,
        reusable_vectorized_params_t *conf,
        reusable_vectorized_runtime_params_t *rt_conf,
        const impl::engine_t *engine, const compute::named_buffer_t &input_buf,
        const compute::named_buffer_t &output_buf,
        const compute::named_buffer_t &stat_buf,
        const compute::named_buffer_t &ss_buf) {
    conf->use_scale = pd->use_scale();
    conf->use_shift = pd->use_shift();
    conf->input_dt = input_buf.data_type;
    conf->output_dt = output_buf.data_type;
    conf->ss_dt = ss_buf.data_type;
    conf->calculate_stats = !pd->stats_are_src();
    conf->save_stats = pd->is_training();
    conf->skip_mean = pd->skip_mean();

    // We require that the lnorm axis is a single dense block, so that it can
    // be represented by a stride + size alone.
    size_t ndims = into<size_t>(input_buf.ndims);
    vector<dim_idx_t> dims = get_dims(ndims);

    memory_desc_wrapper src_mdw(pd->src_md());
    memory_desc_wrapper dst_mdw(pd->dst_md());
    VDISPATCH_LNORM_IC(src_mdw.blocking_desc().inner_nblks == 0
                    && dst_mdw.blocking_desc().inner_nblks == 0,
            "reusable vectorized lnorm not used because source or "
            "destination tensors have blocked memory layouts.");
    conf->require_stateless_addressing = pd->has_large_buffers();

    bool c_is_last_physical = src_mdw.blocking_desc().strides[ndims - 1] == 1;
    VDISPATCH_LNORM_IC(src_mdw.is_dense() && c_is_last_physical,
            "reusable vectorized lnorm not used because the source tensor "
            "is not dense(%s) or the last axis(stride[ndims-1] = %d) "
            "is not continuous.",
            src_mdw.is_dense() ? "true" : "false",
            int(src_mdw.blocking_desc().strides[ndims - 1]));

    const auto *intel_engine = utils::downcast<const intel::engine_t *>(engine);

    conf->sg_size = 0;
    conf->vector_size = 0;
    bool found_compatible_sg_and_vector_size = false;
    for (int sg_size : {32, 16}) {
        for (int vector_size : {8, 4, 2, 1}) {
            bool sg_and_vector_size_ok = is_sg_and_vector_size_compatible(
                    intel_engine, sg_size, vector_size);
            bool sg_stride_ok = is_sg_stride_compatible(
                    into<dim_idx_t>(pd->norm_axis()), sg_size * vector_size);

            if (sg_and_vector_size_ok && sg_stride_ok) {
                conf->sg_size = sg_size;
                conf->vector_size = vector_size;
                found_compatible_sg_and_vector_size = true;
                break;
            }
        }
        if (found_compatible_sg_and_vector_size) break;
    }

    VDISPATCH_LNORM_IC(found_compatible_sg_and_vector_size,
            "reusable vectorized lnorm not used because norm_axis(%ld) "
            "is not a multiple of the vector size and subgroup size.",
            long(pd->norm_axis()));

    conf->unroll = std::min<int>(
            4, (int)pd->norm_axis() / (conf->sg_size * conf->vector_size));

    // Reduction across stat buffers is performed via a subgroup reduction
    dim_idx_t subgroup_idx = MAX_NDIMS;
    compute::named_buffer_t local_buf(compute::name_id_t::local,
            {{subgroup_idx, int64_t(conf->sg_size)}});
    vector<dim_idx_t> dispatch_dims = get_dims(ndims, true);
    dispatch_dims.emplace_back(subgroup_idx);

    std::array<lws_strategy_t::dim_info_t, 3> lws;
    lws[0] = {subgroup_idx, int64_t(conf->sg_size)};
    auto lws_strategy = compute::explicit_lws_strategy_t(conf->sg_size, lws);

    compute::reusable_dispatch_config_t dispatch_config(
            std::move(dispatch_dims), lws_strategy);
    VDISPATCH_LNORM_IC(
            dispatch_config.register_buffer(local_buf) == status::success,
            "failed to register input buffer");
    VDISPATCH_LNORM_IC(
            dispatch_config.register_buffer(input_buf) == status::success,
            "failed to register input buffer");
    VDISPATCH_LNORM_IC(
            dispatch_config.register_buffer(output_buf) == status::success,
            "failed to register output buffer");
    VDISPATCH_LNORM_IC(
            dispatch_config.register_buffer(stat_buf) == status::success,
            "failed to register stat buffer");
    VDISPATCH_LNORM_IC(
            dispatch_config.register_buffer(ss_buf) == status::success,
            "failed to register ss buffer");

    compute::reusable_dispatch_t dispatch;
    VDISPATCH_LNORM_IC(dispatch_config.generate(dispatch) == status::success,
            "failed to generate dispatch_config");
    conf->gws_params = dispatch.get_compile_params();
    rt_conf->gws_params = dispatch.get_runtime_params();

    return status::success;
}

status_t reusable_vectorized_fwd_t::pd_t::init_conf(
        const impl::engine_t *engine) {
    size_t ndims = static_cast<size_t>(src_md()->ndims);
    vector<dim_idx_t> dims = get_dims(ndims);
    vector<dim_idx_t> stat_dims = get_dims(ndims, true);

    //init_scratchpad();
    // FWD buffers:
    // - src: all dims
    // - dst: all dims
    // - stat: (mean/variance) all but last dim
    // - SS: (scale/shift) just the last dim
    compute::named_buffer_t src_buffer(
            compute::name_id_t::src, *src_md(), dims);
    compute::named_buffer_t dst_buffer(
            compute::name_id_t::dst, *dst_md(), dims);
    compute::named_buffer_t stat_buffer(
            compute::name_id_t::stat, *stat_md(), stat_dims);
    compute::named_buffer_t ss_buffer
            = get_ss_buffer(weights_md(), dims.back());
    CHECK(init_conf_common(this, &conf, &rt_conf, engine, src_buffer,
            dst_buffer, stat_buffer, ss_buffer));

    return status::success;
}

compute::kernel_ctx_t reusable_vectorized_params_t::get_kernel_ctx() const {
    compute::kernel_ctx_t kernel_ctx;
    kernel_ctx.set_data_type(input_dt);
    kernel_ctx.require_stateless_addressing(require_stateless_addressing);
    def_data_type(kernel_ctx, input_dt, "SRC");
    def_data_type(kernel_ctx, ss_dt, "WEI");
    def_data_type(kernel_ctx, output_dt, "DST");

    kernel_ctx.define_int("USE_SCALE", use_scale);
    kernel_ctx.define_int("USE_SHIFT", use_shift);
    kernel_ctx.define_int("SKIP_MEAN", skip_mean);
    kernel_ctx.define_int("CALCULATE_STATS", calculate_stats);
    kernel_ctx.define_int("SAVE_STATS", save_stats && calculate_stats);

    kernel_ctx.define_int("SG_SIZE", sg_size);
    kernel_ctx.define_int("VECT_DT_N", vector_size);
    kernel_ctx.define_int("SG_STRIDE", sg_size * vector_size);
    kernel_ctx.define_int("N_UNROLL", unroll);

    gws_params.def_kernel_macros(kernel_ctx);

    return kernel_ctx;
}

status_t reusable_vectorized_fwd_t::execute_forward(
        const exec_ctx_t &ctx) const {
    const auto &rt_conf = pd()->rt_conf;
    const auto &conf = pd()->conf;

    auto &src = CTX_IN_STORAGE(DNNL_ARG_SRC);
    auto &scale = CTX_IN_STORAGE(DNNL_ARG_SCALE);
    auto &shift = CTX_IN_STORAGE(DNNL_ARG_SHIFT);
    auto &dst = CTX_OUT_STORAGE(DNNL_ARG_DST);

    auto &src_scale = CTX_IN_STORAGE(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC);
    auto &dst_scale = CTX_IN_STORAGE(DNNL_ARG_ATTR_SCALES | DNNL_ARG_DST);

    memory_storage_t &mean = pd()->stats_are_src()
            ? CTX_IN_STORAGE(DNNL_ARG_MEAN)
            : CTX_OUT_STORAGE(DNNL_ARG_MEAN);
    memory_storage_t &variance = pd()->stats_are_src()
            ? CTX_IN_STORAGE(DNNL_ARG_VARIANCE)
            : CTX_OUT_STORAGE(DNNL_ARG_VARIANCE);

    compute::kernel_arg_list_t arg_list;
    arg_list.append(src);
    arg_list.append(mean);
    arg_list.append(variance);
    arg_list.append(pd()->norm_axis());
    arg_list.append(dst);
    arg_list.append(scale);
    arg_list.append(shift);
    arg_list.append(pd()->desc()->layer_norm_epsilon);
    arg_list.append(src_scale);
    arg_list.append(dst_scale);
    arg_list.append((int)utils::div_up(
            pd()->norm_axis(), conf.sg_size * conf.vector_size));
    arg_list.append(1.f / (pd()->norm_axis()));

    append_rt_params(arg_list, rt_conf.gws_params);

    return parallel_for(ctx, rt_conf.gws_params.nd_range,
            calculate_lnorm_kernel_, arg_list);
}

} // namespace lnorm
} // namespace intel
} // namespace gpu
} // namespace impl
} // namespace dnnl
