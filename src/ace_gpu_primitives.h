/**
 * @file ace_gpu_primitives.h
 * @brief 共享 GPU 原语前缀字符串（CUDA / HIP 共用；OpenCL 有独立实现）
 *
 * 这些前缀与内核 dtype T 无关，任何内核（任意 T）都可用：
 *   - 混合精度转换：k_f16_to_f32 / k_f32_to_f16 / k_bf16_to_f32 / k_f32_to_bf16
 *     （16 位数据以 unsigned short 位模式存取，用于 FP16/BF16 权重 + FP32 累加）
 *   - k_fma(a,b,c)：融合乘加
 *   - k_ldg(p,i)：只读缓存加载（__ldg）
 *   - k_syncwarp()：warp 内同步
 *   - k_warp_reduce_sum/max/min(v)：warp 级归约（不占共享内存）
 */
#ifndef ACE_GPU_PRIMITIVES_H
#define ACE_GPU_PRIMITIVES_H

static const char* ACE_GPU_MIXED_PREFIX =
    "__device__ inline float k_f16_to_f32(unsigned short h) {\n"
    "    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;\n"
    "    unsigned int exp = (h >> 10) & 0x1Fu;\n"
    "    unsigned int man = h & 0x3FFu;\n"
    "    if (exp == 0u) {\n"
    "        if (man == 0u) return __uint_as_float(sign);\n"
    "        float v = (float)man * 5.9604644775390625e-8f;\n"
    "        return sign ? -v : v;\n"
    "    }\n"
    "    if (exp == 31u) return __uint_as_float(sign | 0x7F800000u | (man << 13));\n"
    "    return __uint_as_float(sign | ((exp + 112u) << 23) | (man << 13));\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_f16(float f) {\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    unsigned int sign = (u >> 16) & 0x8000u;\n"
    "    unsigned int absu = u & 0x7FFFFFFFu;\n"
    "    if (absu >= 0x7F800000u) return (unsigned short)(sign | (absu > 0x7F800000u ? 0x7E00u : 0x7C00u));\n"
    "    if (absu < 0x38800000u) {\n"
    "        if (absu < 0x33000000u) return (unsigned short)sign;\n"
    "        unsigned int e = absu >> 23;\n"
    "        unsigned int mant = (absu & 0x7FFFFFu) | 0x800000u;\n"
    "        unsigned int shift = 126u - e;\n"
    "        unsigned int k = mant >> shift;\n"
    "        unsigned int rem = mant & ((1u << shift) - 1u);\n"
    "        unsigned int half = 1u << (shift - 1u);\n"
    "        if (rem > half || (rem == half && (k & 1u))) k++;\n"
    "        return (unsigned short)(sign | k);\n"
    "    }\n"
    "    unsigned int exp = (absu >> 23) - 112u;\n"
    "    unsigned int mant = absu & 0x7FFFFFu;\n"
    "    unsigned int m = mant >> 13;\n"
    "    unsigned int rem = mant & 0x1FFFu;\n"
    "    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;\n"
    "    if (m >= 1024u) { m = 0u; exp++; }\n"
    "    if (exp >= 31u) return (unsigned short)(sign | 0x7C00u);\n"
    "    return (unsigned short)(sign | (exp << 10) | m);\n"
    "}\n"
    "__device__ inline float k_bf16_to_f32(unsigned short h) {\n"
    "    return __uint_as_float(((unsigned int)h) << 16);\n"
    "}\n"
    "__device__ inline unsigned short k_f32_to_bf16(float f) {\n"
    "    unsigned int u = __float_as_uint(f);\n"
    "    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x40u);\n"
    "    return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);\n"
    "}\n"
    "#define k_fma(a, b, c) fmaf((a), (b), (c))\n"
    "#define k_ldg(p, i) __ldg((p) + (i))\n"
    "#define k_syncwarp() __syncwarp()\n";

static const char* ACE_GPU_WARP_REDUCE =
    "template<typename X> __device__ inline X k_warp_reduce_sum(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); v = v + _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); v = v + _t; }\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_warp_reduce_max(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); if (_t > v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); if (_t > v) v = _t; }\n"
    "    return v;\n"
    "}\n"
    "template<typename X> __device__ inline X k_warp_reduce_min(X v) {\n"
    "    int _ws = k_wave_size();\n"
    "    if (_ws >= 64) { X _t = k_shuffle_down(v, 32); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 16); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 8); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 4); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 2); if (_t < v) v = _t; }\n"
    "    { X _t = k_shuffle_down(v, 1); if (_t < v) v = _t; }\n"
    "    return v;\n"
    "}\n";

/* ---------------------------------------------------------------------------
 * 128-bit 向量访存与打包运算原语（CUDA / HIP 共用；OpenCL/Vulkan 有独立实现）
 *
 * 调用形式五端统一，全部为宏以避免 OpenCL 指针地址空间限定问题：
 *   k_vload4f(p, i, a, b, c, d)  从 ((float*)(p)) + i*4 读 4 个 float
 *   k_vstore4f(p, i, a, b, c, d) 写 4 个 float
 *   k_vload4u(p, i, a, b, c, d)  读 4 个 uint（= 16 个打包 int8）
 *   k_vstore4u(p, i, a, b, c, d) 写 4 个 uint
 *   k_vdot4_i8(...)              两个 ace_u32x4 的 16 个 int8×int8 累加
 *   k_f16x2_to_f32(h2, a, b)     解包一个 32 位字中的两个 FP16
 *   k_bf16x2_to_f32(h2, a, b)    解包一个 32 位字中的两个 BF16
 *   k_f16x2_dot(ha, hb, c)       两个打包 half2 的点积累加到 FP32 c
 *                                （CUDA/HIP 用原生 half2 指令路径，语义五端一致）
 *
 * 对齐时走原生 128-bit 向量 load/store（LDG.E.128 / STG.E.128），
 * 未对齐时退化为标量读写，保证任意子指针安全。
 * --------------------------------------------------------------------------- */
static const char* ACE_GPU_VECTOR_PREFIX =
    "#define k_vload4f(p, i, a, b, c, d) do { \\\n"
    "    const float* _vp = (const float*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long)_vp) & 15UL) == 0UL) { \\\n"
    "        float4 _vv = *reinterpret_cast<const float4*>(_vp); \\\n"
    "        (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "    } else { (a) = _vp[0]; (b) = _vp[1]; (c) = _vp[2]; (d) = _vp[3]; } \\\n"
    "} while (0)\n"
    "#define k_vstore4f(p, i, a, b, c, d) do { \\\n"
    "    float* _vp = (float*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long)_vp) & 15UL) == 0UL) { \\\n"
    "        float4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "        *reinterpret_cast<float4*>(_vp) = _vv; \\\n"
    "    } else { _vp[0] = (a); _vp[1] = (b); _vp[2] = (c); _vp[3] = (d); } \\\n"
    "} while (0)\n"
    "#define k_vload4u(p, i, a, b, c, d) do { \\\n"
    "    const unsigned int* _vp = (const unsigned int*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long)_vp) & 15UL) == 0UL) { \\\n"
    "        uint4 _vv = *reinterpret_cast<const uint4*>(_vp); \\\n"
    "        (a) = _vv.x; (b) = _vv.y; (c) = _vv.z; (d) = _vv.w; \\\n"
    "    } else { (a) = _vp[0]; (b) = _vp[1]; (c) = _vp[2]; (d) = _vp[3]; } \\\n"
    "} while (0)\n"
    "#define k_vstore4u(p, i, a, b, c, d) do { \\\n"
    "    unsigned int* _vp = (unsigned int*)(p) + (i)*4; \\\n"
    "    if ((((unsigned long)_vp) & 15UL) == 0UL) { \\\n"
    "        uint4 _vv; _vv.x = (a); _vv.y = (b); _vv.z = (c); _vv.w = (d); \\\n"
    "        *reinterpret_cast<uint4*>(_vp) = _vv; \\\n"
    "    } else { _vp[0] = (a); _vp[1] = (b); _vp[2] = (c); _vp[3] = (d); } \\\n"
    "} while (0)\n"
    "#define k_vdot4_i8(a0, a1, a2, a3, b0, b1, b2, b3) \\\n"
    "    k_dot4_i8((a0), (b0), k_dot4_i8((a1), (b1), \\\n"
    "              k_dot4_i8((a2), (b2), k_dot4_i8((a3), (b3), 0))))\n"
    "#define k_f16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_f16_to_f32((unsigned short)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_f16_to_f32((unsigned short)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "#define k_bf16x2_to_f32(h2, a, b) do { \\\n"
    "    unsigned int _h = (unsigned int)(h2); \\\n"
    "    (a) = k_bf16_to_f32((unsigned short)(_h & 0xFFFFu)); \\\n"
    "    (b) = k_bf16_to_f32((unsigned short)((_h >> 16) & 0xFFFFu)); \\\n"
    "} while (0)\n"
    "#if defined(__HIP__)\n"
    "__device__ inline float k_f16x2_dot(unsigned int a, unsigned int b, float c) {\n"
    "    union { unsigned int u; __half2 h; } ua, ub;\n"
    "    ua.u = a; ub.u = b;\n"
    "    return amd_mixed_dot(ua.h, ub.h, c, false);\n"
    "}\n"
    "#else\n"
    "__device__ inline float k_f16x2_dot(unsigned int a, unsigned int b, float c) {\n"
    "    union { unsigned int u; __half2 h; } ua, ub;\n"
    "    ua.u = a; ub.u = b;\n"
    "    float2 fa = __half22float2(ua.h);\n"
    "    float2 fb = __half22float2(ub.h);\n"
    "    return c + fa.x * fb.x + fa.y * fb.y;\n"
    "}\n"
    "#endif\n";

#endif /* ACE_GPU_PRIMITIVES_H */
