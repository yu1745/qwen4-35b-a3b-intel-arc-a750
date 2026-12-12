#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qwen4::gpu {

class ExpertCopyQueue {
    struct Entry {
        ze_command_list_handle_t list = nullptr;
        ze_fence_handle_t fence = nullptr;
        bool submitted = false;
    };
    ze_command_queue_handle_t queue_ = nullptr;
    std::vector<Entry> entries_;

    static void check(ze_result_t status) {
        if (status != ZE_RESULT_SUCCESS) throw std::runtime_error("Level Zero expert transfer failed");
    }

public:
    ExpertCopyQueue() = default;
    ExpertCopyQueue(const ExpertCopyQueue &) = delete;
    ExpertCopyQueue & operator=(const ExpertCopyQueue &) = delete;

    ~ExpertCopyQueue() {
        if (!queue_) return;
        zeCommandQueueSynchronize(queue_, UINT64_MAX);
        for (auto & entry : entries_) {
            if (entry.fence) zeFenceDestroy(entry.fence);
            if (entry.list) zeCommandListDestroy(entry.list);
        }
        zeCommandQueueDestroy(queue_);
    }

    bool init(const sycl::context & context, const sycl::device & device, size_t count) {
        constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
        if (device.get_backend() != backend) return false;
        const auto native_device = sycl::get_native<backend>(device);
        const auto native_context = sycl::get_native<backend>(context);
        uint32_t groups = 0;
        check(zeDeviceGetCommandQueueGroupProperties(native_device, &groups, nullptr));
        std::vector<ze_command_queue_group_properties_t> properties(groups);
        for (auto & group : properties) group.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        check(zeDeviceGetCommandQueueGroupProperties(native_device, &groups, properties.data()));
        uint32_t ordinal = 0;
        for (; ordinal < groups; ++ordinal) {
            const auto flags = properties[ordinal].flags;
            if ((flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                !(flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) break;
        }
        if (ordinal == groups) return false;
        ze_command_queue_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        desc.ordinal = ordinal;
        desc.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        desc.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        check(zeCommandQueueCreate(native_context, native_device, &desc, &queue_));
        ze_command_list_desc_t list{};
        list.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        list.commandQueueGroupOrdinal = ordinal;
        ze_fence_desc_t fence{};
        fence.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
        entries_.resize(count);
        for (auto & entry : entries_) {
            check(zeCommandListCreate(native_context, native_device, &list, &entry.list));
            check(zeFenceCreate(queue_, &fence, &entry.fence));
        }
        return true;
    }

    void submit(size_t index, uint8_t * dst, const uint8_t * src, size_t bytes, size_t piece) {
        auto & entry = entries_.at(index);
        if (entry.submitted || !piece) throw std::logic_error("invalid expert copy submission");
        check(zeCommandListReset(entry.list));
        check(zeFenceReset(entry.fence));
        for (size_t offset = 0; offset < bytes; offset += piece) {
            check(zeCommandListAppendMemoryCopy(entry.list, dst + offset, src + offset,
                                                std::min(piece, bytes - offset), nullptr, 0, nullptr));
        }
        check(zeCommandListClose(entry.list));
        check(zeCommandQueueExecuteCommandLists(queue_, 1, &entry.list, entry.fence));
        entry.submitted = true;
    }

    bool complete(size_t index) {
        auto & entry = entries_.at(index);
        if (!entry.submitted) throw std::logic_error("missing expert copy submission");
        const auto status = zeFenceQueryStatus(entry.fence);
        if (status == ZE_RESULT_NOT_READY) return false;
        check(status);
        entry.submitted = false;
        return true;
    }
};

}
