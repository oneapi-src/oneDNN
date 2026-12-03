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

add_unit_test(cpu x64_float8
    FILTERS
        test_ref_float8_conversions.*
        test_jit_float8_conversions.*
        test_f16_conversions.*
    SOURCES
        ${DIR}/test_float8.cpp)
add_unit_test(cpu x64_ir
    FILTERS
        IRBuilderTests.*
        RegConfigTests.*
        AllocatorTests.*
        EmitterTests.*
        IntegrationTests.*
        DumpTests.*
    SOURCES
        ${DIR}/test_ir.cpp)
add_unit_test(cpu x64_xbyak_no_exception
    FILTERS
        jit_generator_test.*
    SOURCES
        ${DIR}/test_xbyak_no_exception.cpp)
