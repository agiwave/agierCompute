/**
 * @file vulkan_device.c
 * @brief Vulkan backend device management
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

VkInstance g_vk_instance = VK_NULL_HANDLE;
int g_vk_initialized = 0;
#ifdef SHADERC_AVAILABLE
shaderc_compiler_t g_shaderc_compiler = NULL;
#endif

ace_error_t vk_init(ace_backend_info_t* info) {
    (void)info;
    if (g_vk_initialized) return ACE_OK;

    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "AgierCompute",
        .applicationVersion = 1,
        .pEngineName = "ACE",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_2
    };
    VkInstanceCreateInfo create_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info
    };

    if (vkCreateInstance(&create_info, NULL, &g_vk_instance) != VK_SUCCESS) {
        printf("[Vulkan] Failed to create instance\n");
        return ACE_ERROR_BACKEND;
    }

#ifdef SHADERC_AVAILABLE
    g_shaderc_compiler = shaderc_compiler_initialize();
    printf("[Vulkan] Backend initialized (with shaderc)\n");
#else
    printf("[Vulkan] Backend initialized\n");
#endif
    g_vk_initialized = 1;
    return ACE_OK;
}

void vk_shutdown(ace_backend_info_t* info) {
    (void)info;
#ifdef SHADERC_AVAILABLE
    if (g_shaderc_compiler) {
        shaderc_compiler_release(g_shaderc_compiler);
        g_shaderc_compiler = NULL;
    }
#endif
    if (g_vk_instance) {
        vkDestroyInstance(g_vk_instance, NULL);
        g_vk_instance = VK_NULL_HANDLE;
    }
    g_vk_initialized = 0;
}

ace_error_t vk_device_count(int* count) {
    if (!g_vk_initialized) {
        *count = 0;
        return ACE_OK;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(g_vk_instance, &n, NULL);
    *count = (int)n;
    return ACE_OK;
}

ace_error_t vk_device_get(int idx, void** dev) {
    if (!g_vk_initialized) return ACE_ERROR_DEVICE;

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(g_vk_instance, &count, NULL);
    if (idx >= (int)count) return ACE_ERROR_DEVICE;

    VkPhysicalDevice* devices = (VkPhysicalDevice*)malloc(count * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(g_vk_instance, &count, devices);

    vk_device_internal_t* d = (vk_device_internal_t*)calloc(1, sizeof(*d));
    d->dev = (vk_device_t*)calloc(1, sizeof(vk_device_t));
    d->dev->physical_device = devices[idx];
    vkGetPhysicalDeviceProperties(d->dev->physical_device, &d->dev->props);
    vkGetPhysicalDeviceMemoryProperties(d->dev->physical_device, &d->dev->mem_props);
    {
        VkPhysicalDeviceSubgroupProperties sg_props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
        };
        VkPhysicalDeviceProperties2 props2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sg_props
        };
        vkGetPhysicalDeviceProperties2(d->dev->physical_device, &props2);
        d->dev->subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 1;
    }

    /* 检测设备特性并初始化类型表 */
    vk_device_features_t features;
    vk_detect_device_features(d->dev->physical_device, &features);
    vk_dtype_table_init(&d->dtype_table, &features);

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d->dev->physical_device, &qcount, NULL);
    VkQueueFamilyProperties* qprops = (VkQueueFamilyProperties*)malloc(qcount * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(d->dev->physical_device, &qcount, qprops);
    for (uint32_t i = 0; i < qcount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            d->dev->queue_family = i;
            break;
        }
    }
    free(qprops);

    /* ---- Runtime-extension feature/extension detection (shared with
     * vulkan_runtime_ext.c: enables bufferDeviceAddress, external memory fd,
     * timeline semaphores on the VkDevice created below) ---- */
    vk_ext_detect(d->dev);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &priority
    };

    /* Enable optional VkDevice extensions detected above (KHR suffix names
     * are core aliases in the 1.4 headers). */
    const char* ext_names[8];
    int ext_count = 0;
    if (d->dev->has_bda)            ext_names[ext_count++] = VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_FENCE_FD_EXTENSION_NAME;
    if (d->dev->has_external_memory) ext_names[ext_count++] = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;

    /* Optional feature structs chained into VkDeviceCreateInfo. */
    VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES
    };
    VkPhysicalDeviceVulkan12Features feat12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    };
    VkPhysicalDeviceTimelineSemaphoreFeatures tls_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
    };
    void* next = NULL;
    if (d->dev->api_version_12) {
        /* Request bufferDeviceAddress through the 1.2 chain. */
        feat12.bufferDeviceAddress = d->dev->has_bda ? VK_TRUE : VK_FALSE;
        feat12.pNext = &bda_feat;
        next = &feat12;
    } else if (d->dev->has_bda) {
        next = &bda_feat;
    }
    if (d->dev->has_timeline_semaphore) {
        tls_feat.timelineSemaphore = VK_TRUE;
        tls_feat.pNext = next;
        next = &tls_feat;
    }
    /* 启用 8/16 位存储与 shaderFloat16/shaderInt8：自定义内核用 int8_t/uint8_t
     * 参数表达 int8 KV/量化权重，用 float16_t 表达 FP16。先查询再只启用支持的特性。 */
    VkPhysicalDevice8BitStorageFeatures storage8_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES
    };
    VkPhysicalDevice16BitStorageFeatures storage16_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES
    };
    VkPhysicalDeviceShaderFloat16Int8Features float16_int8_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES
    };
    {
        VkPhysicalDeviceFeatures2 q2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
        };
        storage8_feat.pNext = &storage16_feat;
        storage16_feat.pNext = &float16_int8_feat;
        q2.pNext = &storage8_feat;
        vkGetPhysicalDeviceFeatures2(d->dev->physical_device, &q2);
    }
    if (storage8_feat.storageBuffer8BitAccess) {
        storage8_feat.pNext = next;
        next = &storage8_feat;
    }
    if (storage16_feat.storageBuffer16BitAccess) {
        storage16_feat.pNext = next;
        next = &storage16_feat;
    }
    if (float16_int8_feat.shaderFloat16 || float16_int8_feat.shaderInt8) {
        float16_int8_feat.pNext = next;
        next = &float16_int8_feat;
    }
    feat2.pNext = next;

    VkDeviceCreateInfo dev_info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qinfo,
        .enabledExtensionCount = (uint32_t)ext_count,
        .ppEnabledExtensionNames = ext_names,
        .pNext = &feat2
    };

    VkResult create_res = vkCreateDevice(d->dev->physical_device, &dev_info, NULL, &d->dev->device);
    if (create_res != VK_SUCCESS) {
        printf("[Vulkan] vkCreateDevice failed: %d (dev=%s)\n",
               (int)create_res, d->dev->props.deviceName);
        free(d->dev);
        free(d);
        free(devices);
        return ACE_ERROR_DEVICE;
    }

    vkGetDeviceQueue(d->dev->device, d->dev->queue_family, 0, &d->dev->queue);

    /* Resolve optional runtime-extension function pointers now that the
     * VkDevice exists (downgrades has_bda / has_external_memory if the
     * loader does not provide them). */
    vk_ext_resolve_fns(d->dev);

    VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    vkCreateCommandPool(d->dev->device, &pool_info, NULL, &d->dev->cmd_pool);

    /* Transient pool for stream command buffers (created eagerly so stream
     * create never fails on allocation). */
    VkCommandPoolCreateInfo stream_pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = d->dev->queue_family,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                 VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    };
    vkCreateCommandPool(d->dev->device, &stream_pool_info, NULL, &d->dev->stream_pool);

    /* Timing query pool (one pair per dispatch slot; reset per submit). */
    VkQueryPoolCreateInfo qp_info = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2
    };
    vkCreateQueryPool(d->dev->device, &qp_info, NULL, &d->timing_pool);

    d->kernel_count = 0;
    d->cmd_buffer_index = 0;

    /* 预分配命令缓冲池 */
    VkCommandBufferAllocateInfo cmd_alloc = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = d->dev->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = MAX_CMD_BUFFERS
    };
    vkAllocateCommandBuffers(d->dev->device, &cmd_alloc, d->cmd_buffers);

    /* 创建 fence 和 semaphore */
    VkFenceCreateInfo fence_info = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT
    };
    VkSemaphoreCreateInfo sem_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO
    };

    for (int i = 0; i < MAX_CMD_BUFFERS; i++) {
        vkCreateFence(d->dev->device, &fence_info, NULL, &d->fences[i]);
        vkCreateSemaphore(d->dev->device, &sem_info, NULL, &d->semaphores[i]);
    }

    printf("[Vulkan] Device: %s\n", d->dev->props.deviceName);
    free(devices);
    *dev = d;
    return ACE_OK;
}

void vk_device_release(void* dev) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (d) {
        /* Free command buffers */
        vkFreeCommandBuffers(d->dev->device, d->dev->cmd_pool, MAX_CMD_BUFFERS, d->cmd_buffers);

        /* Free fences and semaphores */
        for (int i = 0; i < MAX_CMD_BUFFERS; i++) {
            vkDestroyFence(d->dev->device, d->fences[i], NULL);
            vkDestroySemaphore(d->dev->device, d->semaphores[i], NULL);
        }

        /* Free cached kernels */
        for (int i = 0; i < d->kernel_count; i++) {
            vk_cached_kernel_t* k = &d->kernels[i];
            if (k->pipeline) vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
            if (k->layout) vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
            if (k->desc_layout) vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
            if (k->shader) vkDestroyShaderModule(d->dev->device, k->shader, NULL);
            if (k->desc_pool) vkDestroyDescriptorPool(d->dev->device, k->desc_pool, NULL);
            free(k->name);
            free(k->src);
        }
        if (d->timing_pool) vkDestroyQueryPool(d->dev->device, d->timing_pool, NULL);
        if (d->dev->stream_pool) vkDestroyCommandPool(d->dev->device, d->dev->stream_pool, NULL);
        vkDestroyCommandPool(d->dev->device, d->dev->cmd_pool, NULL);
        vkDestroyDevice(d->dev->device, NULL);
        free(d->dev);
        free(d);
    }
}

ace_error_t vk_device_props(void* dev, void* props) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    ace_device_props_t* p = (ace_device_props_t*)props;
    if (!d || !p) return ACE_ERROR_DEVICE;

    memset(p, 0, sizeof(*p));
    p->type = (ace_device_type_t)ACE_BACKEND_DEVICE_VULKAN;
    strncpy(p->name, d->dev->props.deviceName, sizeof(p->name) - 1);
    strcpy(p->vendor, "Vulkan");
    p->total_memory = d->dev->mem_props.memoryHeaps[0].size;
    p->max_threads = d->dev->props.limits.maxComputeWorkGroupSize[0];
    /* 使用 maxComputeWorkGroupInvocations 估算 compute units */
    p->compute_units = (int)(d->dev->props.limits.maxComputeWorkGroupInvocations / 
                             d->dev->props.limits.maxComputeWorkGroupSize[0]);
    if (p->compute_units < 1) p->compute_units = 1;
    p->max_shared_memory = (size_t)d->dev->props.limits.maxComputeSharedMemorySize;
    p->max_shared_memory_optin = p->max_shared_memory;
    p->max_shared_memory_per_cu = p->max_shared_memory;
    p->warp_size = (size_t)(d->dev->subgroup_size ? d->dev->subgroup_size : 0);
    return ACE_OK;
}

#endif /* VULKAN_AVAILABLE */
