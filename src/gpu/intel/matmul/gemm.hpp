/*******************************************************************************
* Copyright 2020 Intel Corporation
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

#ifndef GPU_INTEL_MATMUL_GEMM_HPP
#define GPU_INTEL_MATMUL_GEMM_HPP

#include <functional>

#include "common/c_types_map.hpp"
#include "common/matmul_pd.hpp"
#include "common/memory_desc.hpp"
#include "common/primitive.hpp"
#include "common/primitive_attr_quant.hpp"
#include "common/primitive_desc_iterator.hpp"
#include "common/verbose.hpp"
#include "gpu/intel/gemm/utils.hpp"
#include "gpu/intel/logging.hpp"
#include "gpu/intel/matmul/config.hpp"
#include "gpu/intel/primitive.hpp"
#include "gpu/intel/utils.hpp"

namespace dnnl {
namespace impl {
namespace gpu {
namespace intel {
namespace matmul {

// The tensors and attributes seen by the gemm. normalize() reduces their
// number of dims by folding batch dims into each other and into M, where the
// gemm doesn't need them. e.g. 1x8x5x1x64:1x8x1x64xN -> 8x5x64:8x64xN
struct gemm_mds_t {
    gemm_mds_t(const matmul::pd_t &pd, const primitive_attr_t &attr)
        : a(*pd.src_md())
        , b(*pd.weights_md())
        , c(*pd.dst_md())
        , with_bia(pd.weights_md(1)->ndims > 0)
        , scales(attr.scales_)
        , zp(attr.zero_points_)
        , pr(attr.precomputed_reductions_)
        , post_ops(attr.post_ops_)
        , dropout(attr.dropout_) {
        if (with_bia) bia = *pd.weights_md(1);
    }

    // Merges as many dims as possible. Returns true if any dim was merged.
    bool normalize() {
        const int ndims = a.ndims;

        // Merge batch dims together, one at a time. e.g.
        // 8x8x8x8x1xK:1x1x8x1xKxN -> 64x8x8x1xK:1x8x1xKxN
        int num_merged = 0;
        for (int i = 1; i < ndims - 2; i++) {
            const int q = i - num_merged;
            auto can_merge = [&](const memory_desc_t &md, int) {
                return mergeable(md.dims, c.dims, q - 1, q);
            };
            if (merge(q - 1, q, can_merge)) num_merged++;
        }

        // Fold the last batch dim into the M dimension. Merging into M is
        // exactly the batch merge for A and C. B has no M dim, since the gemm
        // broadcasts B to every row of A, so it only needs to keep its number
        // of elements, i.e. the dim being dropped must be broadcast.
        // e.g. 64x8x8x1xK:1x8x1xKxN -> 64x8x8xK:1x8xKxN
        if (ndims > 2) {
            const int p = a.ndims - 3, q = p + 1;
            auto can_merge = [&](const memory_desc_t &md, int arg) {
                return arg == DNNL_ARG_WEIGHTS
                        ? md.dims[p] == 1
                        : mergeable(md.dims, c.dims, p, q);
            };
            merge(p, q, can_merge);
        }
        return a.ndims != ndims;
    }

    // Replaces the attributes and mds of the gemm with the normalized ones.
    void apply(primitive_attr_t &attr, memory_desc_t &a_md,
            memory_desc_t &b_md, memory_desc_t &c_md,
            memory_desc_t &bias_md) const {
        attr.scales_ = scales;
        attr.zero_points_ = zp;
        attr.precomputed_reductions_ = pr;
        attr.post_ops_ = post_ops;
        attr.dropout_ = dropout;
        a_md = a;
        b_md = b;
        c_md = c;
        if (with_bia) bias_md = bia;
        gpu_debug() << "matmul reshape: "
                    << rt_mds2str(primitive_kind::matmul, &a_md, &b_md,
                               &bias_md, &c_md)
                    << ", " << attr2str(&attr) << ", "
                    << rt_dims2fmt_str(
                               primitive_kind::matmul, &a_md, &b_md, &c_md)
                    << "\n";
    }

    memory_desc_t a, b, c, bia;
    bool with_bia;
    scales_t scales;
    zero_points_t zp;
    precomputed_reductions_t pr;
    post_ops_t post_ops;
    dropout_t dropout;

private:
    // Decides for each md, right before it is merged, if it allows the merge.
    // arg is the gemm argument of the md, or 0 if it is not an operand.
    using can_merge_t = std::function<bool(const memory_desc_t &, int arg)>;

    // Calls f(md, arg) for every md that has the dims of an operand, until f
    // returns false. arg is the operand it belongs to, or 0 if none.
    template <typename F>
    bool for_each_md(F f) {
        if (!f(a, DNNL_ARG_SRC) || !f(b, DNNL_ARG_WEIGHTS)
                || !f(c, DNNL_ARG_DST))
            return false;
        if (with_bia && !f(bia, 0)) return false;
        // The dropout output mask has the shape of C.
        if (dropout.has_output_mask() && !f(dropout.dropout_desc_, 0))
            return false;
        for (int i = 0; i < post_ops.len(); i++) {
            auto &po = post_ops.entry_[i];
            if (!po.is_binary()) continue;
            if (!f(po.binary.src1_desc, 0)) return false;
            if (po.is_binary_with_ternary_op() && !f(po.binary.src2_desc, 0))
                return false;
        }
        return true;
    }

    // Folds dim q into dim p and erases dim q, shifting later dims down.
    static void merge_dims(dim_t *d, int ndims, int p, int q) {
        d[p] *= d[q];
        for (int k = q; k < ndims - 1; k++)
            d[k] = d[k + 1];
    }

    // Dims d can merge dims p and q if both are broadcast (size 1), or p is
    // full and q is full or grouped. tdims are the dims of the tensor d
    // applies to. Only q can be grouped (1 < d < tdims), since a merged dim
    // has a single group size that applies to q.
    static bool mergeable(
            const dim_t *d, const dim_t *tdims, int p, int q) {
        return (d[p] == 1 && d[q] == 1)
                || (d[p] == tdims[p] && (d[q] > 1 || d[q] == tdims[q]));
    }

    static int dims_to_mask(const dim_t *d, int ndims) {
        int mask = 0;
        for (int i = 0; i < ndims; i++)
            mask |= (d[i] > 1) << i;
        return mask;
    }

    static bool is_reshaped_quant(const quant_entry_t &entry) {
        return !entry.has_default_values() && !entry.is_host_scalar();
    }

    // Reshapes md in place. memory_desc_reshape can fail. If so, fail
    // gracefully so we can use batched gemm instead of skipping entirely.
    static bool merge_md(memory_desc_t &md, int p, int q) {
        dims_t dims;
        utils::array_copy(dims, md.dims, md.ndims);
        merge_dims(dims, md.ndims, p, q);
        memory_desc_t merged;
        if (memory_desc_reshape(merged, md, md.ndims - 1, dims)
                != status::success)
            return false;
        md = merged;
        return true;
    }

    // Quantization has a few wrinkles...
    // Example: --attr-scales=src:per_ocic:f16:1x128 4x1x4096:1x4096x16
    // The src scales tensor has dimensions 1x32
    // We have two options since we can't change the scales tensor dimensions:
    // (1) Change mask from 6 -> 3 (both remaining dims masked) and change grouping
    //     -> src:per_ocic:4x128
    // (2) Change mask from 6 -> 2 (just K dim masked) and don't change grouping
    //     -> src:per_dim_1:1x128
    // Currently gemmstone only supports (1) so that's what we'll do here.
    // TODO: (2) has more optimization potential and is more reusable - implement
    // this option in gemmstone.

    // To implement path (1) above: masks are renegerated from merged
    // quantization dims, keeping the last two dims masked/unmasked together
    static bool merge_quant(quant_entries_t &entries, int arg,
            const memory_desc_t &md, const memory_desc_t &merged_md, int p,
            int q) {
        const quant_entry_t &entry = entries.get(arg);
        if (!is_reshaped_quant(entry)) return true;
        memory_desc_t qmd;
        CHECK_BOOL(entry.get_md(qmd, md));
        dims_t qdims;
        utils::array_copy(qdims, qmd.dims, md.ndims);
        if (!mergeable(qdims, md.dims, p, q)) return false;
        merge_dims(qdims, md.ndims, p, q);
        const int nd = merged_md.ndims;
        int mask = dims_to_mask(qdims, nd);
        dims_t dims {};
        int qndims = 0;
        const dim_t *tdims = merged_md.dims;
        auto is_grouped
                = [&](int i) { return qdims[i] > 1 && qdims[i] < tdims[i]; };
        // dynamic dst scales require grouping, cannot optimize it away
        const bool grouped = is_grouped(nd - 2) || is_grouped(nd - 1)
                || (arg == DNNL_ARG_DST && entry.is_dynamic());
        if (grouped) {
            mask |= 3 << (nd - 2);
            qndims = 2;
            dims[0] = tdims[nd - 2] / qdims[nd - 2];
            dims[1] = tdims[nd - 1] / qdims[nd - 1];
        }
        quant_entry_t reshaped_entry;
        CHECK_BOOL(reshaped_entry.set(mask, entry.get_data_type(), qndims,
                dims, false, entry.get_quantization_mode()));
        CHECK_BOOL(entries.set(arg, reshaped_entry));
        return true;
    }

    // Merges dim q into dim p of every tensor, or leaves everything unchanged
    // and returns false. Everything is updated on a copy, which replaces this
    // once no check can fail anymore.
    bool merge(int p, int q, const can_merge_t &can_merge) {
        const int ndims = a.ndims;
        gemm_mds_t next = *this;

        // Reshapes an md and, for operands, its quantization entries.
        auto merge_one = [&](memory_desc_t &md, int arg) {
            const memory_desc_t before = md;
            if (!can_merge(before, arg) || !merge_md(md, p, q)) return false;
            if (arg == 0) return true;
            return merge_quant(next.scales, arg, before, md, p, q)
                    && merge_quant(next.zp, arg, before, md, p, q)
                    && (arg == DNNL_ARG_DST
                            || merge_quant(next.pr, arg, before, md, p, q));
        };
        if (!next.for_each_md(merge_one)) return false;

        // Prelu has a mask, but no md. Its dims are derived from C.
        for (int i = 0; i < next.post_ops.len(); i++) {
            auto &po = next.post_ops.entry_[i];
            if (!po.is_prelu()) continue;
            dims_t pdims;
            for (int d = 0; d < ndims; d++)
                pdims[d] = po.prelu.mask >> d & 1 ? c.dims[d] : 1;
            if (!mergeable(pdims, c.dims, p, q)) return false;
            merge_dims(pdims, ndims, p, q);
            po.prelu.mask = dims_to_mask(pdims, ndims - 1);
        }

        *this = next;
        gpu_debug() << "matmul reshape: merged dim " << q << " into " << p
                    << "\n";
        return true;
    }
};

struct gemm_t : public primitive_t {
    using primitive_t::primitive_t;
    struct pd_t : public matmul::pd_t {
        using matmul::pd_t::pd_t;

        DECLARE_COMMON_PD_T(gemm_pd_ ? gemm_pd_->name() : "gemm_t", gemm_t);

        status_t init(const impl::engine_t *engine) {
            using namespace data_type;

            primitive_attr_t gemm_attr;
            gemm_attr.fpmath_ = attr()->fpmath_;
            gemm_attr.acc_mode_ = attr()->acc_mode_;
            gemm_attr.deterministic_ = attr()->deterministic_;
            gemm_attr.rounding_mode_ = attr()->rounding_mode_;
            gemm_attr.scales_ = attr()->scales_;
            gemm_attr.precomputed_reductions_ = attr()->precomputed_reductions_;
            gemm_attr.zero_points_ = attr()->zero_points_;
            gemm_attr.post_ops_ = attr()->post_ops_;
            gemm_attr.dropout_ = attr()->dropout_;
            if (attr()->gpu_attr_)
                gemm_attr.gpu_attr_ = attr()->gpu_attr_->clone();

            // The pd's own mds keep their original dims, which
            // set_default_params() relies on. Work on copies.
            memory_desc_t a_md = *src_md(), b_md = *weights_md(),
                          c_md = *dst_md(), bias_md = *weights_md(1);
            const auto acc_dt = desc()->accum_data_type;

            // Check for grouped encoding early before reshape attempts
            VDISPATCH_MATMUL(
                    is_dense_format_kind(), VERBOSE_UNSUPPORTED_SPARSE_CFG);

            // reduce output is not handled by the reshape logic.
            gemm_mds_t mds(*this, gemm_attr);
            const bool allow_reshape
                    = gpu_utils::dev_getenv("GEMM_ALLOW_RESHAPE", true);
            if (!with_reduce() && allow_reshape && mds.normalize())
                mds.apply(gemm_attr, a_md, b_md, c_md, bias_md);

            if (with_reduce()) {
                VDISPATCH_MATMUL(reduce_kind() == matmul_reduce_kind::src,
                        VERBOSE_UNSUPPORTED_ATTR);
                sum_ab_ = sum_ab::sum_a_row;
                sum_ab_type_ = reduce_md()->data_type;
            }

            // We create a gemm_pd and resolve 'any' desc by querying gemm_pd
            VDISPATCH_MATMUL_SC(
                    create_gemm_pd(gemm_pd_, engine, &a_md, &b_md, &c_md,
                            &bias_md, acc_dt, &gemm_attr, false, sum_ab_,
                            sum_ab_type_),
                    VERBOSE_PRIMITIVE_CREATION_FAIL, "gemm");
            VDISPATCH_MATMUL_SC(set_default_params(), VERBOSE_UNSUPPORTED_TAG);
            VDISPATCH_MATMUL_SC(attr_.set_default_formats(dst_md(0)),
                    VERBOSE_UNSUPPORTED_POSTOP);

            init_scratchpad();

            return status::success;
        }

        status_t query(query_t what, int idx, void *result) const override {
            if (what == query::gpu_kernel_count && gemm_pd_)
                return gemm_pd_->query(what, idx, result);
            return matmul::pd_t::query(what, idx, result);
        }

        std::shared_ptr<primitive_desc_t> gemm_pd_;
        sum_ab_t sum_ab_ = sum_ab::sum_none;
        data_type_t sum_ab_type_ = data_type::undef;

    private:
        // We cannot change the number of dimensions in the input mds.
        // Grab the gemm_pd_ mds (which should have resolved any tags
        // by now) and unsquash the squashed dims
        status_t set_default_params() {
            auto update_md
                    = [](memory_desc_t &md,
                              const memory_desc_t &reshaped_md) -> status_t {
                if (md.ndims == reshaped_md.ndims) {
                    md = reshaped_md;
                } else {
                    CHECK(memory_desc_reshape(
                            md, reshaped_md, md.ndims, md.dims));
                }
                return status::success;
            };

            CHECK(update_md(src_md_, *gemm_pd_->arg_md(DNNL_ARG_SRC_0)));
            CHECK(update_md(weights_md_, *gemm_pd_->arg_md(DNNL_ARG_SRC_1)));
            CHECK(update_md(dst_md_, *gemm_pd_->arg_md(DNNL_ARG_DST)));
            if (with_bias())
                CHECK(update_md(bias_md_, *gemm_pd_->arg_md(DNNL_ARG_BIAS)));
            return status::success;
        }

        void init_scratchpad() {
            auto scratchpad = scratchpad_registry().registrar();
            scratchpad.book(memory_tracking::names::key_nested,
                    gemm_pd_->scratchpad_registry());
        }
    };

    status_t init(impl::engine_t *engine) override {
        return create_nested_primitive(gemm_, pd()->gemm_pd_, engine);
    }

    status_t execute(const exec_ctx_t &ctx) const override;

private:
    const pd_t *pd() const { return (const pd_t *)primitive_t::pd().get(); }
    std::shared_ptr<impl::primitive_t> gemm_;
};

} // namespace matmul
} // namespace intel
} // namespace gpu
} // namespace impl
} // namespace dnnl

#endif
