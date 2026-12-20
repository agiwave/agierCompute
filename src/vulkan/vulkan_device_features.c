/**
 * @file vulkan_device_features.c
 * @brief Vulkan 设备特性检测
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <string.h>

/**
 * @brief 检测 Vulkan 物理设备的特性
 *
 * 检测内容:
 * - shaderFloat16: FP16 着色器支持
 * - shaderInt8: INT8 着色器支持
 * - shaderInt16: INT16 着色器支持
 * - storageBuffer16BitAccess: 16 位存储缓冲区支持
 * - storageBuffer8BitAccess: 8 位存储缓冲区支持
 * - shaderBFloat16: BF16 着色器支持 (VK_EXT_shader_bfloat16)
 * - shaderFloat64: FP64 着色器支持
 * - shaderInt64: INT64 着色器支持
 * - shaderBufferFloat32/64AtomicAdd: 浮点原子 (VK_EXT_shader_atomic_float)
 */
void vk_detect_device_features(VkPhysicalDevice physical_device, vk_device_features_t* features) {
    /* 初始化特性为 0 */
    memset(features, 0, sizeof(*features));

    /* 获取 Vulkan 1.1 特性 */
    VkPhysicalDeviceFeatures2 features2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
    };

    /* Vulkan 1.2 的 16/8 位存储特性 */
    VkPhysicalDevice16BitStorageFeatures storage16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES
    };

    VkPhysicalDevice8BitStorageFeaturesKHR storage8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES_KHR
    };

    /* Vulkan 1.2 的整数特性 */
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR float16_int8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR
    };

    /* 浮点原子特性（VK_EXT_shader_atomic_float，1.4 头已提升为核心结构体） */
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT
    };

    /* 链接特性结构体 */
    features2.pNext = &storage16;
    storage16.pNext = &storage8;
    storage8.pNext = &float16_int8;
    float16_int8.pNext = &atomic_float;

#ifdef VK_EXT_shader_bfloat16
    /* BF16 扩展特性 */
    VkPhysicalDeviceShaderBFloat16FeaturesKHR bfloat16 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR
    };
    atomic_float.pNext = &bfloat16;
#endif

    /* 获取物理设备特性 */
    vkGetPhysicalDeviceFeatures2(physical_device, &features2);

    /* 记录检测结果 */
    features->has_float16 = float16_int8.shaderFloat16;
    features->has_int8 = float16_int8.shaderInt8;
    features->has_int16 = features2.features.shaderInt16;
    features->has_16bit_storage = storage16.storageBuffer16BitAccess;
    features->has_8bit_storage = storage8.storageBuffer8BitAccess;
    
    /* 64 位类型支持检测 - 使用 Vulkan 核心特性 */
    features->has_float64 = features2.features.shaderFloat64;
    features->has_int64 = features2.features.shaderInt64;
    /* 64 位存储支持 - 某些实现可能在 storageBuffer16BitAccess 中报告 */
    /* 保守起见，只有当明确支持 64 位操作时才认为支持 */
    features->has_64bit_storage = features->has_float64 || features->has_int64;
    
    /* BF16 扩展可能不可用，使用条件编译 */
#ifdef VK_EXT_shader_bfloat16
    features->has_bfloat16 = bfloat16.shaderBFloat16;
#else
    features->has_bfloat16 = 0;
#endif

    /* 浮点原子：buffer 32/64 位 atomicAdd 能力。
     * 不支持时翻译器用 int-CAS 位模式仿真（atomic float add 的保守回退）。 */
    features->has_atomic_float = atomic_float.shaderBufferFloat32AtomicAdd ? 1 : 0;
    features->has_atomic_float64 = atomic_float.shaderBufferFloat64AtomicAdd ? 1 : 0;

    printf("[Vulkan] Device features detected:\n");
    printf("  - shaderFloat16: %d\n", features->has_float16);
    printf("  - shaderInt8: %d\n", features->has_int8);
    printf("  - shaderInt16: %d\n", features->has_int16);
    printf("  - storageBuffer16BitAccess: %d\n", features->has_16bit_storage);
    printf("  - storageBuffer8BitAccess: %d\n", features->has_8bit_storage);
    printf("  - shaderFloat64: %d\n", features->has_float64);
    printf("  - shaderInt64: %d\n", features->has_int64);
    printf("  - storageBuffer64BitAccess: %d\n", features->has_64bit_storage);
    printf("  - shaderBFloat16: %d\n", features->has_bfloat16);
    printf("  - shaderBufferFloat32AtomicAdd: %d\n", features->has_atomic_float);
    printf("  - shaderBufferFloat64AtomicAdd: %d\n", features->has_atomic_float64);
}

/**
 * @brief 检测运行时扩展所需的设备能力（Vulkan 1.2 特性 / 扩展支持）
 *
 * 在 vkCreateDevice 之前调用，结果决定：
 *  - 启用哪些 VkDevice 扩展（buffer device address / external memory fd / ...）
 *  - VkDeviceCreateInfo 中链接哪些特性结构体
 *  - vulkan_runtime_ext.c 中哪些 op 可用
 */
void vk_ext_detect(vk_device_t* dev) {
    if (!dev) return;

    /* Vulkan 1.2+ 报告（1.4 header 下 API version 恒 >= 1.1 结构可用） */
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    };
    VkPhysicalDeviceTimelineSemaphoreFeatures tls = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES
    };
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
    };
    f11.pNext = &f12;
    f12.pNext = &tls;
    tls.pNext = &bda;
    f2.pNext = &f11;

    vkGetPhysicalDeviceFeatures2(dev->physical_device, &f2);

    /* Walk the chain to locate each feature struct (order is stable but be safe). */
    VkPhysicalDeviceTimelineSemaphoreFeatures* found_tls = NULL;
    VkPhysicalDeviceBufferDeviceAddressFeatures* found_bda = NULL;
    for (VkBaseOutStructure* p = (VkBaseOutStructure*)&f2; p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
            found_tls = (VkPhysicalDeviceTimelineSemaphoreFeatures*)p;
        else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)
            found_bda = (VkPhysicalDeviceBufferDeviceAddressFeatures*)p;
    }

    dev->api_version_12 = (VK_VERSION_MAJOR(dev->props.apiVersion) >= 1 &&
                           VK_VERSION_MINOR(dev->props.apiVersion) >= 2);

    /* bufferDeviceAddress: prefer the 1.2 feature, fall back to KHR struct */
    dev->has_bda = (found_bda && found_bda->bufferDeviceAddress) ? 1 : 0;

    /* Timeline semaphores: VK 1.2 feature or KHR fallback struct */
    dev->has_timeline_semaphore = (found_tls && found_tls->timelineSemaphore) ? 1 : 0;

    /* externalMemory: VK 1.1 core feature; fd export depends on driver support.
     * Note: externalMemory is NOT a field of VkPhysicalDeviceVulkan12Features
     * (it lives in the KHR external memory feature chains). Probe the
     * VK_KHR_external_memory_capabilities chain instead; if the struct is
     * unavailable in this header set, fall back to "assume supported" and
     * let vk_ext_resolve_fns verify the loader symbols. */
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_FEATURES
    {
        VkPhysicalDeviceExternalMemoryFeaturesKHR emf = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_FEATURES
        };
        VkPhysicalDeviceFeatures2 f2em = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &emf
        };
        vkGetPhysicalDeviceFeatures2(dev->physical_device, &f2em);
        dev->has_external_memory = emf.externalMemoryFeatures ? 1 : 0;
    }
#else
    dev->has_external_memory = 1;  /* resolved/verified in vk_ext_resolve_fns */
#endif

    /* NOTE: function pointers are resolved after vkCreateDevice by
     * vk_ext_resolve_fns(); has_bda / has_external_memory above are the
     * *requested* values - the loader availability is verified there. */

    printf("[Vulkan] Runtime extensions: bda=%d timeline=%d external_mem=%d api12=%d\n",
           dev->has_bda, dev->has_timeline_semaphore, dev->has_external_memory,
           dev->api_version_12);
}

/**
 * @brief 设备创建后解析运行时扩展函数指针（loader 直接链接或经 ProcAddr）
 */
void vk_ext_resolve_fns(vk_device_t* dev) {
    if (!dev || !dev->device) return;

    dev->pfn_bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(
        dev->device, "vkGetBufferDeviceAddress");
    dev->pfn_mem_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(
        dev->device, "vkGetMemoryFdKHR");
    dev->pfn_fence_fd = (PFN_vkGetFenceFdKHR)vkGetDeviceProcAddr(
        dev->device, "vkGetFenceFdKHR");
    dev->pfn_sem_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(
        dev->device, "vkGetSemaphoreFdKHR");

    if (dev->pfn_bda) dev->has_bda = 1;
    if (!dev->pfn_mem_fd || !dev->pfn_fence_fd || !dev->pfn_sem_fd)
        dev->has_external_memory = 0;
}

#endif /* VULKAN_AVAILABLE */