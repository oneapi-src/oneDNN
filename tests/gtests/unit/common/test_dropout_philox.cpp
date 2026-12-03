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

#include <cstdint>
#include <limits>

#include "dnnl_test_common.hpp"
#include "gtest/gtest.h"

#include "src/common/math_utils.hpp"

namespace dnnl {

// With seed 42 and offset 1, index 32653 draws the 16-bit value 0 and index
// 703 draws 0xFFFF. The expected 32-bit values are fixed here so that the
// test does not depend on how the generator is implemented.
TEST(test_dropout_philox, BoundaryHalfwords) {
    EXPECT_EQ(impl::math::philox4x32_dropout(uint64_t(32653), 42, 1), 0x8000u);
    EXPECT_EQ(
            impl::math::philox4x32_dropout(uint64_t(703), 42, 1), 0xFFFF8000u);
}

// TODO: check the decision of ref_dropout() instead of repeating its formula
// here, once internal symbols are easier to use from unit tests.
TEST(test_dropout_philox, BoundaryKeepDecisions) {
    const double max = double(std::numeric_limits<uint32_t>::max());
    const uint32_t zero
            = impl::math::philox4x32_dropout(uint64_t(32653), 42, 1);
    const uint32_t full = impl::math::philox4x32_dropout(uint64_t(703), 42, 1);

    // p = 0 keeps every element, including the one that draws 0.
    EXPECT_TRUE(zero > max * 0.0);
    EXPECT_TRUE(full > max * 0.0);

    // p = 0.99999 can still keep an element, the one that draws 0xFFFF.
    EXPECT_FALSE(zero > max * 0.99999f);
    EXPECT_TRUE(full > max * 0.99999f);

    // p = 1 drops every element.
    EXPECT_FALSE(zero > max * 1.f);
    EXPECT_FALSE(full > max * 1.f);
}

} // namespace dnnl
