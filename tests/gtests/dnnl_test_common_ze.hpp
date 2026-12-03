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

#ifndef DNNL_TEST_COMMON_ZE_HPP
#define DNNL_TEST_COMMON_ZE_HPP

#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_debug.h"
#include "oneapi/dnnl/dnnl_ze.hpp"
#include "gtest/gtest.h"

// Define a separate macro, that does not clash with ZE_CHECK from the library.
#define TEST_ZE_CHECK(x) \
    do { \
        int s = int(x); \
        EXPECT_EQ(s, ZE_RESULT_SUCCESS) << "Level Zero error: " << s; \
    } while (0)

// If there's one device found, return `true`, otherwise, `false`.
inline bool find_ze_device(ze_driver_handle_t *adriver = nullptr,
        ze_device_handle_t *adevice = nullptr,
        ze_context_handle_t *acontext = nullptr) {
    uint32_t driver_count = 1;
    ze_init_driver_type_desc_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC;
    desc.flags = ZE_INIT_DRIVER_TYPE_FLAG_GPU;
    ze_driver_handle_t local_driver = nullptr;
    TEST_ZE_CHECK(zeInitDrivers(&driver_count, &local_driver, &desc));
    if (adriver) *adriver = local_driver;

    uint32_t device_count = 1;
    ze_device_handle_t local_device = nullptr;
    TEST_ZE_CHECK(zeDeviceGet(local_driver, &device_count, &local_device));
    if (adevice) *adevice = local_device;

    if (acontext) {
        ze_context_desc_t context_desc = {};
        context_desc.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        ze_context_handle_t local_context = nullptr;
        TEST_ZE_CHECK(
                zeContextCreate(local_driver, &context_desc, &local_context));
        *acontext = local_context;
    }

    return (bool)local_device;
}

// Returns a command list handle which user must destroy at the end.
inline ze_command_list_handle_t create_command_list(ze_context_handle_t ze_ctx,
        ze_device_handle_t ze_dev, bool in_order = true) {
    ze_command_queue_desc_t command_queue_desc {};
    command_queue_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
    command_queue_desc.ordinal = 0;
    command_queue_desc.index = 0;
    // Note: when there's no in_order flag, it means out_of_order.
    command_queue_desc.flags = in_order ? ZE_COMMAND_QUEUE_FLAG_IN_ORDER : 0;
    command_queue_desc.mode = ZE_COMMAND_QUEUE_MODE_DEFAULT;
    command_queue_desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    ze_command_list_handle_t interop_ze_list = nullptr;
    TEST_ZE_CHECK(zeCommandListCreateImmediate(
            ze_ctx, ze_dev, &command_queue_desc, &interop_ze_list));
    return interop_ze_list;
}

#endif
