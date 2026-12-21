/**
 * @file vulkan_kernel.c
 * @brief Vulkan backend kernel compilation and execution
 */
#include "vulkan_backend.h"

#ifdef VULKAN_AVAILABLE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef SHADERC_AVAILABLE

static ace_error_t compile_spirv(const char* glsl_src, uint32_t** spirv_out,
                                 size_t* spirv_size_out, const ace_kernel_def_t* def) {
    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    if (!compiler) {
        return ACE_ERROR_COMPILE;
    }

    /* 使用 compile options 显式指定 SPIR-V 1.3 / Vulkan 1.1 目标：
     * subgroup 原语（GL_KHR_shader_subgroup_*）与 GL_EXT_shader_atomic_float
     * 都要求 SPIR-V >= 1.3，默认目标（1.0）会编译失败。 */
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    if (options) {
        shaderc_compile_options_set_target_env(options,
                                               shaderc_target_env_vulkan,
                                               shaderc_env_version_vulkan_1_1);
        /* 每核编译配置：优化级别 + tile/unroll 宏（fast-math 通过宏间接体现） */
        if (def && def->config) {
            const ace_compile_config_t* cc = (const ace_compile_config_t*)def->config;
            char def_buf[128];
            if (cc->fast_math) {
                shaderc_compile_options_set_optimization_level(options,
                                                               shaderc_optimization_level_performance);
            }
            if (cc->unroll > 0) {
                snprintf(def_buf, sizeof(def_buf), "%d", cc->unroll);
                shaderc_compile_options_add_macro_definition(
                    options, "ACE_UNROLL", strlen("ACE_UNROLL"),
                    def_buf, strlen(def_buf));
            }
            if (cc->tile_size > 0) {
                snprintf(def_buf, sizeof(def_buf), "%d", cc->tile_size);
                shaderc_compile_options_add_macro_definition(
                    options, "ACE_TILE", strlen("ACE_TILE"),
                    def_buf, strlen(def_buf));
            }
        }
    }

    shaderc_compilation_result_t result = shaderc_compile_into_spv(
        compiler,
        glsl_src, strlen(glsl_src),
        shaderc_compute_shader,
        "main",
        "main",
        options
    );

    if (options) shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);

    if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
            printf("[Vulkan] Shader compilation error:\n%s\n", shaderc_result_get_error_message(result));
        shaderc_result_release(result);
        return ACE_ERROR_COMPILE;
    }

    *spirv_size_out = shaderc_result_get_length(result);
    *spirv_out = (uint32_t*)malloc(*spirv_size_out);
    memcpy(*spirv_out, shaderc_result_get_bytes(result), *spirv_size_out);

    shaderc_result_release(result);
    return ACE_OK;
}

#endif /* SHADERC_AVAILABLE */

static ace_error_t create_pipeline_for_block(vk_device_internal_t* d, vk_cached_kernel_t* k,
                                               const uint32_t block[3]) {
    uint32_t spec_data[3] = {
        block[0] ? block[0] : 1,
        block[1] ? block[1] : 1,
        block[2] ? block[2] : 1
    };
    VkSpecializationMapEntry entries[3] = {
        { 0, 0 * sizeof(uint32_t), sizeof(uint32_t) },
        { 1, 1 * sizeof(uint32_t), sizeof(uint32_t) },
        { 2, 2 * sizeof(uint32_t), sizeof(uint32_t) }
    };
    VkSpecializationInfo spec_info = {
        .mapEntryCount = 3,
        .pMapEntries = entries,
        .dataSize = sizeof(spec_data),
        .pData = spec_data
    };

    VkPipelineShaderStageCreateInfo stage_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = k->shader,
        .pName = "main",
        .pSpecializationInfo = &spec_info
    };

    VkComputePipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage_info,
        .layout = k->layout
    };

    VkPipeline new_pipeline = VK_NULL_HANDLE;
    VkResult result = vkCreateComputePipelines(d->dev->device, VK_NULL_HANDLE, 1,
                                               &pipeline_info, NULL, &new_pipeline);
    if (result != VK_SUCCESS) {
        return ACE_ERROR_COMPILE;
    }

    if (k->pipeline) {
        vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
    }
    k->pipeline = new_pipeline;
    k->block[0] = spec_data[0];
    k->block[1] = spec_data[1];
    k->block[2] = spec_data[2];
    return ACE_OK;
}

static ace_error_t create_pipeline(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                                    int* n_buffers, int* n_scalars, const uint32_t block[3]) {
    if (d->kernel_count >= MAX_CACHED_KERNELS) return ACE_ERROR_COMPILE;

    vk_cached_kernel_t* k = &d->kernels[d->kernel_count];
    k->id = ace_kernel_cache_key(kernel_def);
    k->name = strdup(kernel_def->name);
    k->src = strdup(kernel_def->src);

    /* 翻译 GLSL 代码 */
    ace_dtype_t dtype = (ace_dtype_t)kernel_def->dtype;
    char* glsl_src = vk_translate_to_glsl(d, kernel_def->name, kernel_def->src, dtype, n_buffers, n_scalars);
    k->n_buffers = *n_buffers;
    k->n_scalars = *n_scalars;

    /* 调试输出（ACE_DEBUG_KERNEL=1 时打印生成的 GLSL 代码） */
    {
        static int dbg = -1;
        if (dbg < 0) {
            const char* v = getenv("ACE_DEBUG_KERNEL");
            dbg = (v && v[0] && v[0] != '0') ? 1 : 0;
        }
        if (dbg) {
            printf("[Vulkan] Generated GLSL for %s (dtype=%d):\n---\n%s\n---\n",
                   kernel_def->name, dtype, glsl_src);
        }
    }

    /* 编译 SPIR-V */
    uint32_t* spirv = NULL;
    size_t spirv_size = 0;

#ifdef SHADERC_AVAILABLE
    ace_error_t err = compile_spirv(glsl_src, &spirv, &spirv_size, kernel_def);
    if (err != ACE_OK) {
        free(glsl_src);
        return ACE_ERROR_COMPILE;
    }

    /* 保存 SPIR-V 到文件用于调试 */
    /*
    FILE* f = fopen("/tmp/test.spv", "wb");
    if (f) {
        fwrite(spirv, 1, spirv_size, f);
        fclose(f);
    }
    */
#else
    (void)spirv;
    (void)spirv_size;
    free(glsl_src);
    return ACE_ERROR_COMPILE;
#endif

    /* 验证 SPIR-V 魔数 */
    if (spirv_size < 4 || spirv[0] != 0x07230203) {
        printf("[Vulkan] Invalid SPIR-V magic number: 0x%08x\n", spirv[0]);
        free(spirv);
        free(glsl_src);
        return ACE_ERROR_COMPILE;
    }

    /* 创建 Shader Module */
    VkShaderModuleCreateInfo sm_info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spirv_size,
        .pCode = spirv
    };

    VkResult result = vkCreateShaderModule(d->dev->device, &sm_info, NULL, &k->shader);
    if (result != VK_SUCCESS) {
        free(spirv);
        free(glsl_src);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    /* 现在可以 free spirv 和 glsl */
    free(spirv);
    free(glsl_src);

    /* 创建 Descriptor Set Layout */
    VkDescriptorSetLayoutBinding bindings[12];
    int binding_count = 0;
    for (int i = 0; i < *n_buffers && i < 12; i++) {
        bindings[binding_count].binding = i;
        bindings[binding_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[binding_count].descriptorCount = 1;
        bindings[binding_count].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[binding_count].pImmutableSamplers = NULL;
        binding_count++;
    }

    VkDescriptorSetLayoutCreateInfo dsl_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = binding_count,
        .pBindings = bindings
    };

    result = vkCreateDescriptorSetLayout(d->dev->device, &dsl_info, NULL, &k->desc_layout);
    if (result != VK_SUCCESS) {
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    /* 创建 Pipeline Layout - 需要预先计算 push constants 的大小 */
    VkPushConstantRange pc_range = {0};
    VkPipelineLayoutCreateInfo pl_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &k->desc_layout
    };

    if (*n_scalars > 0) {
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        /* 计算 push constants 大小，考虑 8 字节对齐
         * 第一个参数总是 int (4 字节)，后续参数根据 GLSL 类型确定大小
         */
        size_t total_size = 0;
        for (int i = 0; i < *n_scalars; i++) {
            int param_size = 4;  /* 默认 4 字节 */
            if (i == 0) {
                /* 第一个参数是 int */
                param_size = 4;
            } else {
                /* 后续参数根据 dtype 确定大小 */
                if (kernel_def->dtype == ACE_DTYPE_FLOAT64 ||
                    kernel_def->dtype == ACE_DTYPE_INT64) {
                    param_size = 8;
                } else if (kernel_def->dtype == ACE_DTYPE_FLOAT16 ||
                           kernel_def->dtype == ACE_DTYPE_BFLOAT16 ||
                           kernel_def->dtype == ACE_DTYPE_INT8 ||
                           kernel_def->dtype == ACE_DTYPE_UINT8) {
                    param_size = 2;
                } else {
                    param_size = 4;
                }
            }

            /* 对齐处理 */
            if (param_size == 8) {
                total_size = (total_size + 7) & ~7;  /* 8 字节对齐 */
                total_size += 8;
            } else if (param_size == 2) {
                total_size = (total_size + 3) & ~3;  /* 4 字节对齐 */
                total_size += 4;
            } else {
                total_size += 4;
            }
        }
        pc_range.size = total_size;
        pl_info.pushConstantRangeCount = 1;
        pl_info.pPushConstantRanges = &pc_range;
    }

    result = vkCreatePipelineLayout(d->dev->device, &pl_info, NULL, &k->layout);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    /* 创建 Compute Pipeline（通过 specialization constants 设置工作组大小） */
    ace_error_t pipeline_err = create_pipeline_for_block(d, k, block);
    if (pipeline_err != ACE_OK) {
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return pipeline_err;
    }

    /* 创建 Descriptor Pool 和 Set */
    VkDescriptorPoolSize pool_sizes[12];
    int pool_size_count = 0;
    for (int i = 0; i < binding_count; i++) {
        pool_sizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sizes[pool_size_count].descriptorCount = 1;
        pool_size_count++;
    }

    VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = pool_size_count,
        .pPoolSizes = pool_sizes
    };

    result = vkCreateDescriptorPool(d->dev->device, &pool_info, NULL, &k->desc_pool);
    if (result != VK_SUCCESS) {
        vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    VkDescriptorSetAllocateInfo set_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = k->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &k->desc_layout
    };

    result = vkAllocateDescriptorSets(d->dev->device, &set_info, &k->desc_set);
    if (result != VK_SUCCESS) {
        vkDestroyDescriptorPool(d->dev->device, k->desc_pool, NULL);
        vkDestroyPipeline(d->dev->device, k->pipeline, NULL);
        vkDestroyPipelineLayout(d->dev->device, k->layout, NULL);
        vkDestroyDescriptorSetLayout(d->dev->device, k->desc_layout, NULL);
        vkDestroyShaderModule(d->dev->device, k->shader, NULL);
        free(k->name);
        free(k->src);
        return ACE_ERROR_COMPILE;
    }

    d->kernel_count++;
    return ACE_OK;
}

static vk_cached_kernel_t* find_cached_kernel(vk_device_internal_t* d, int kernel_id) {
    for (int i = 0; i < d->kernel_count; i++) {
        if (d->kernels[i].id == kernel_id) {
            return &d->kernels[i];
        }
    }
    return NULL;
}

/* ============================================================================
 * Shared prepare/record helpers (used by the sync path below and by the
 * async runtime-extension path in vulkan_runtime_ext.c).
 *
 * vk_prepare_kernel: compile (or fetch from cache) the pipeline for the
 * given kernel definition and workgroup size, update the descriptor set to
 * point at the current buffer arguments, and pack scalar args into push_data
 * following the same layout the pipeline layout was built with.
 *
 * IMPORTANT: vkUpdateDescriptorSets is a CPU-side operation that MUST run
 * BEFORE vkBeginCommandBuffer (some drivers - notably NVIDIA - reject or
 * mis-order descriptor updates issued while a command buffer is being
 * recorded against a set that the same buffer will bind). All descriptor
 * updating therefore lives here, in the prepare phase; vk_record_dispatch
 * only issues the vkCmdBind* recording calls.
 *
 * vk_record_dispatch: bind pipeline + descriptors + push constants and
 * emit vkCmdDispatch into `cmd`. Caller owns begin/end of the command
 * buffer. Descriptors must already have been updated by vk_prepare_kernel.
 * ============================================================================ */

ace_error_t vk_prepare_kernel(vk_device_internal_t* d, ace_kernel_def_t* kernel_def,
                              void** args, size_t* sizes, int n,
                              const uint32_t block[3],
                              const vk_cached_kernel_t** k_out,
                              uint8_t* push_data, size_t* push_size_out) {
    if (!d || !d->dev || !kernel_def || !k_out || !push_data || !push_size_out)
        return ACE_ERROR_DEVICE;

    int kernel_id = ace_kernel_cache_key(kernel_def);
    vk_cached_kernel_t* k = find_cached_kernel(d, kernel_id);

    if (!k) {
        int n_buffers = 0, n_scalars = 0;
        ace_error_t err = create_pipeline(d, kernel_def, &n_buffers, &n_scalars, block);
        if (err != ACE_OK) return err;
        k = &d->kernels[d->kernel_count - 1];
    } else {
        if (k->block[0] != block[0] || k->block[1] != block[1] || k->block[2] != block[2]) {
            ace_error_t err = create_pipeline_for_block(d, k, (uint32_t*)block);
            if (err != ACE_OK) return err;
        }
    }

    /* Update the descriptor set to reference the current buffer arguments.
     * CPU-side, must precede vkBeginCommandBuffer (see header comment). */
    if (k->n_buffers > 0 && k->desc_set != VK_NULL_HANDLE) {
        VkWriteDescriptorSet writes[12];
        VkDescriptorBufferInfo buf_infos[12];
        memset(writes, 0, sizeof(writes));
        memset(buf_infos, 0, sizeof(buf_infos));
        int buf_idx = 0;
        for (int i = 0; i < n && buf_idx < k->n_buffers && buf_idx < 12; i++) {
            if (sizes[i] <= 0) {
                vk_buffer_t* buf = (vk_buffer_t*)args[i];
                if (!buf) return ACE_ERROR_DEVICE;
                buf_infos[buf_idx].buffer = buf->buffer;
                buf_infos[buf_idx].offset = 0;
                buf_infos[buf_idx].range = VK_WHOLE_SIZE;

                writes[buf_idx].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[buf_idx].dstSet = k->desc_set;
                writes[buf_idx].dstBinding = buf_idx;
                writes[buf_idx].descriptorCount = 1;
                writes[buf_idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[buf_idx].pBufferInfo = &buf_infos[buf_idx];
                buf_idx++;
            }
        }
        if (buf_idx > 0)
            vkUpdateDescriptorSets(d->dev->device, buf_idx, writes, 0, NULL);
    }

    /* Pack scalar args into push_data (same layout as create_pipeline's
     * push-constant size computation: 8B align for 8B params, 4B align
     * for 2B params padded to 4). */
    size_t push_size = 0;
    int scalar_idx = 0;
    for (int i = 0; i < n && scalar_idx < k->n_scalars; i++) {
        if (sizes[i] > 0) {
            int param_size = (int)sizes[i];
            if (param_size == 8) {
                push_size = (push_size + 7) & ~(size_t)7;
                memcpy(&push_data[push_size], args[i], 8);
                push_size += 8;
            } else if (param_size == 2) {
                push_size = (push_size + 3) & ~(size_t)3;
                memcpy(&push_data[push_size], args[i], 2);
                memset(&push_data[push_size + 2], 0, 2);
                push_size += 4;
            } else {
                memcpy(&push_data[push_size], args[i], 4);
                push_size += 4;
            }
            scalar_idx++;
        }
    }

    *k_out = k;
    *push_size_out = push_size;
    return ACE_OK;
}

ace_error_t vk_record_dispatch(vk_device_internal_t* d, VkCommandBuffer cmd,
                               const vk_cached_kernel_t* k,
                               void** args, size_t* sizes, int n,
                               const uint8_t* push_data, size_t push_size) {
    (void)args; (void)sizes; (void)n;  /* descriptors already updated in prepare */
    if (!d || !d->dev || !cmd || !k) return ACE_ERROR_DEVICE;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipeline);

    if (k->n_buffers > 0 && k->desc_set != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k->layout,
                                0, 1, &k->desc_set, 0, NULL);
    }

    if (push_size > 0) {
        vkCmdPushConstants(cmd, k->layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_size, push_data);
    }

    return ACE_OK;
}

ace_error_t vk_kernel_launch(void* dev, ace_kernel_def_t* kernel_def,
                              ace_launch_config_t* cfg, void** args, size_t* sizes, int n) {
    vk_device_internal_t* d = (vk_device_internal_t*)dev;
    if (!d || !d->dev || !d->dev->queue) return ACE_ERROR_LAUNCH;

    uint32_t block[3] = {
        (uint32_t)(cfg->block[0] ? cfg->block[0] : 1),
        (uint32_t)(cfg->block[1] ? cfg->block[1] : 1),
        (uint32_t)(cfg->block[2] ? cfg->block[2] : 1)
    };

    /* Compile (or fetch from cache) the pipeline and pack push constants. */
    const vk_cached_kernel_t* k = NULL;
    uint8_t push_data[256];
    size_t push_size = 0;
    ace_error_t err = vk_prepare_kernel(d, kernel_def, args, sizes, n,
                                        block, &k, push_data, &push_size);
    if (err != ACE_OK) return err;

    /* 使用环形命令缓冲池 */
    int cmd_idx = d->cmd_buffer_index;
    VkCommandBuffer cmd = d->cmd_buffers[cmd_idx];
    VkFence fence = d->fences[cmd_idx];

    /* 等待之前的 fence */
    vkWaitForFences(d->dev->device, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences(d->dev->device, 1, &fence);

    /* 重置命令缓冲 */
    vkResetCommandBuffer(cmd, 0);

    VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    vkBeginCommandBuffer(cmd, &begin_info);

    err = vk_record_dispatch(d, cmd, k, args, sizes, n, push_data, push_size);
    if (err != ACE_OK) {
        vkEndCommandBuffer(cmd);
        return err;
    }

    vkCmdDispatch(cmd, (uint32_t)cfg->grid[0], (uint32_t)cfg->grid[1], (uint32_t)cfg->grid[2]);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        return ACE_ERROR_LAUNCH;
    }

    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd
    };

    if (vkQueueSubmit(d->dev->queue, 1, &submit, fence) != VK_SUCCESS) {
        return ACE_ERROR_LAUNCH;
    }
    /* 当前运行时默认同步，保证 buffer_read 和后续 launch 能看到结果。 */
    if (vkWaitForFences(d->dev->device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return ACE_ERROR_LAUNCH;
    }

    /* 更新命令缓冲索引 */
    d->cmd_buffer_index = (cmd_idx + 1) % MAX_CMD_BUFFERS;

    return ACE_OK;
}

#endif /* VULKAN_AVAILABLE */
