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
#include <cstdint>
#include <vector>

#include "dnnl_test_common.hpp"
#include "gtest/gtest.h"

#include "src/common/math_utils.hpp"
#include "src/cpu/primitive_attr_postops.hpp"

namespace dnnl {

// With seed 42 and offset 1, index 32653 draws the 16-bit value 0 and index
// 703 draws 0xFFFF. The expected 32-bit values are fixed here so that the
// test does not depend on how the generator is implemented.
TEST(test_dropout_philox, BoundaryHalfwords) {
    EXPECT_EQ(impl::math::philox4x32_dropout(uint64_t(32653), 42, 1), 0x8000u);
    EXPECT_EQ(
            impl::math::philox4x32_dropout(uint64_t(703), 42, 1), 0xFFFF8000u);
}

TEST(test_dropout_philox, BoundaryKeepDecisions) {
    const impl::dim_t zero = 32653;
    const impl::dim_t full = 703;
    // ref_dropout() writes the decision at mask[idx].
    std::vector<uint8_t> mask(std::max(zero, full) + 1);
    const auto keeps = [&](impl::dim_t idx, float p) {
        impl::cpu::ref_dropout(1.f, mask.data(), idx, p, 42, 1);
        return mask[idx] != 0;
    };

    // p = 0 keeps every element, including the one that draws 0.
    EXPECT_TRUE(keeps(zero, 0.f));
    EXPECT_TRUE(keeps(full, 0.f));

    // p = 0.99999 can still keep an element, the one that draws 0xFFFF.
    EXPECT_FALSE(keeps(zero, 0.99999f));
    EXPECT_TRUE(keeps(full, 0.99999f));

    // p = 1 drops every element.
    EXPECT_FALSE(keeps(zero, 1.f));
    EXPECT_FALSE(keeps(full, 1.f));
}

} // namespace dnnl
