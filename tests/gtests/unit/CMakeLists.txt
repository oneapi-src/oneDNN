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

# Unit tests may use any library symbol with external linkage. They link the
# static archive of the library objects instead of the shipped library.
#
# A single binary per component keeps disk usage low, as every binary pulls
# most of the library in. Each test case gets its own ctest target running the
# binary with a `--gtest_filter`, so a crash or a process-wide state (e.g.,
# environment variables read once) doesn't leak between cases.
#
# Binaries and ctest targets are created in this directory to get the same
# compile options for all sources and the ctest working directory where
# binaries reside. Component subdirectories only declare test cases.

set(DNNL_UNIT_COMPONENTS common cpu)

if(DNNL_ENABLE_MAX_CPU_ISA)
    add_definitions_with_host_compiler(-DDNNL_ENABLE_MAX_CPU_ISA)
endif()

if(DNNL_ENABLE_CPU_ISA_HINTS)
    add_definitions_with_host_compiler(-DDNNL_ENABLE_CPU_ISA_HINTS)
endif()

# Adds SOURCES to the unit test binary of `component` and registers a
# `test_unit_<component>_<name>` ctest target that runs only tests matching
# any of FILTERS. FILTERS must hold positive gtest patterns only, as the
# unregistered tests guard joins all patterns of a component into a single
# negative filter. One pattern per line keeps a suite addition a single-line
# change.
function(add_unit_test component name)
    cmake_parse_arguments(arg "" "" "FILTERS;SOURCES" ${ARGN})
    list(JOIN arg_FILTERS ":" filter)
    set_property(GLOBAL APPEND PROPERTY DNNL_UNIT_${component}_SOURCES
            ${arg_SOURCES})
    set_property(GLOBAL APPEND PROPERTY DNNL_UNIT_${component}_NAMES ${name})
    set_property(GLOBAL APPEND PROPERTY DNNL_UNIT_${component}_FILTERS ${filter})
endfunction()

add_subdirectory(common)
if(NOT DNNL_CPU_RUNTIME STREQUAL "NONE")
    add_subdirectory(cpu)
endif()

foreach(component ${DNNL_UNIT_COMPONENTS})
    get_property(sources GLOBAL PROPERTY DNNL_UNIT_${component}_SOURCES)
    if(NOT sources)
        continue()
    endif()

    set(exe test_unit_${component})
    add_executable(${exe} ${MAIN_SRC_GTEST} ${sources})
    target_link_libraries(${exe} ${LIB_PACKAGE_NAME}_unit_archive dnnl_gtest)
    maybe_configure_windows_test(${exe} TARGET)

    get_property(names GLOBAL PROPERTY DNNL_UNIT_${component}_NAMES)
    get_property(filters GLOBAL PROPERTY DNNL_UNIT_${component}_FILTERS)
    list(LENGTH names n_names)
    math(EXPR last "${n_names} - 1")
    foreach(i RANGE ${last})
        list(GET names ${i} name)
        list(GET filters ${i} filter)
        add_dnnl_test(${exe}_${name} ${exe} --gtest_filter=${filter})
        maybe_configure_windows_test(${exe}_${name} TEST)
    endforeach()

    # A test matching no filter is built but never run by ctest. Listing the
    # tests outside of all filters catches it without parsing sources, and
    # unlike `gtest_discover_tests` it doesn't run binaries at build time,
    # which cross-compiled builds can't do.
    list(JOIN filters ":" registered)
    set(guard ${exe}_unregistered)
    add_dnnl_test(${guard} ${exe} --gtest_list_tests
            --gtest_filter=-${registered})
    # gtest lists a test suite as `<suite>.` on its own line, optionally
    # followed by a `  # TypeParam = ...` comment.
    set_tests_properties(${guard} PROPERTIES
            FAIL_REGULAR_EXPRESSION "[A-Za-z0-9_/]+\\.(\r?\n|  #)")
    maybe_configure_windows_test(${guard} TEST)
endforeach()
