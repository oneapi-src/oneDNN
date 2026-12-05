/*******************************************************************************
* Copyright 2022 Intel Corporation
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

#ifndef COMMON_PRIMITIVE_DESC_IFACE_HPP
#define COMMON_PRIMITIVE_DESC_IFACE_HPP

#include "oneapi/dnnl/dnnl.h"

#include "c_types_map.hpp"
#include "cache_blob.hpp"
#include "cache_hit_types.hpp"
#include "primitive_desc_iterator.hpp"

namespace dnnl {
namespace impl {

status_t primitive_desc_create(primitive_desc_iface_t **primitive_desc_iface,
        engine_t *engine, const op_desc_t *op_desc,
        const primitive_desc_iface_t *hint_fwd_pd, const primitive_attr_t *attr,
        engine_t *src_engine = nullptr, engine_t *dst_engine = nullptr);
}
} // namespace dnnl

// dnnl_primitive_desc is a user facing entity that has an alias
// primitive_desc_iface_t for internal use.
// The primitive_desc_iface_t is responsible for holding:
// 1. impl::primitive_desc_t - a primitive descriptor implementation that
// can be stored in the primitive cache as part of the primitive implementation
// to which it belongs
// 2. engine_t - a dnnl engine
struct dnnl_primitive_desc {
    dnnl_primitive_desc(const std::shared_ptr<dnnl::impl::primitive_desc_t> &pd,
            const dnnl::impl::engine_t *engine);

    dnnl_primitive_desc(const dnnl::impl::engine_t *engine,
            const dnnl::impl::op_desc_t *op_desc,
            const dnnl::impl::primitive_attr_t *attr,
            const dnnl::impl::primitive_desc_t *hint_fwd_pd,
            const dnnl::impl::engine_t *src_engine = nullptr,
            const dnnl::impl::engine_t *dst_engine = nullptr);

    virtual ~dnnl_primitive_desc() = default;

    dnnl::impl::status_t init();
    dnnl::impl::status_t next_impl();
    const char *info() const;
    std::string info_with_runtime_dims(const dnnl::impl::memory_desc_t *src_md,
            const dnnl::impl::memory_desc_t *wei_md,
            const dnnl::impl::memory_desc_t *bia_md,
            const dnnl::impl::memory_desc_t *dst_md) const;
    dnnl::impl::engine_t *engine() const;
    const dnnl::impl::primitive_attr_t *attr() const;
    virtual dnnl::impl::engine_t *scratchpad_engine() const;

    virtual dnnl::impl::engine_t *src_engine() const;
    virtual dnnl::impl::engine_t *dst_engine() const;

    virtual dnnl::impl::status_t query(
            dnnl::impl::query_t what, int idx, void *result) const;

    virtual dnnl::impl::status_t create_primitive_iface(
            std::pair<primitive_iface_t *, dnnl::impl::cache_state_t>
                    &primitive_iface,
            const dnnl::impl::cache_blob_t &cache_blob) const;

    const std::shared_ptr<dnnl::impl::primitive_desc_t> &impl() const;

protected:
    std::unique_ptr<dnnl::impl::primitive_desc_iterator_t> pd_iterator_;
    // TODO: Extend iterator to support concat and sum primitives.
    // Until it's done we need to have primitive descriptor (`pd_`) and
    // engine (engine_) here.
    std::shared_ptr<dnnl::impl::primitive_desc_t> pd_;
    const dnnl::impl::engine_t *engine_ = nullptr;
};

#endif
