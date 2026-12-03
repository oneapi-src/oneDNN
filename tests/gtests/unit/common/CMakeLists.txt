#===============================================================================
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#===============================================================================


set(DIR ${CMAKE_CURRENT_SOURCE_DIR})

add_unit_test(common bcast_strategy
    FILTERS
        *bcast_strategy_test_t.*
    SOURCES
        ${DIR}/test_bcast_strategy.cpp)
add_unit_test(common bfloat16
    FILTERS
        test_bfloat16_*.*
    SOURCES
        ${DIR}/test_bfloat16.cpp)
add_unit_test(common comparison_operators
    FILTERS
        comparison_operators_t.*
    SOURCES
        ${DIR}/test_comparison_operators.cpp)
add_unit_test(common dnnl_threading
    FILTERS
        test_parallel.*
        *test_parallel_nd_t.*
    SOURCES
        ${DIR}/test_dnnl_threading.cpp)
add_unit_test(common dropout_philox
    FILTERS
        test_dropout_philox.*
    SOURCES
        ${DIR}/test_dropout_philox.cpp)
add_unit_test(common env_vars_dnnl
    FILTERS
        dnnl_*var_test.*
    SOURCES
        ${DIR}/test_env_vars_dnnl.cpp)
add_unit_test(common env_vars_onednn
    FILTERS
        onednn_*var_test.*
    SOURCES
        ${DIR}/test_env_vars_onednn.cpp)
add_unit_test(common nibble
    FILTERS
        test_limits.*
        test_*_conversion.*
        test_sizing.*
        test_type_helpers.*
        test_nibble_layout.*
    SOURCES
        ${DIR}/test_nibble.cpp)
