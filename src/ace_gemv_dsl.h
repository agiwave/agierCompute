/**
 * @file ace_gemv_dsl.h
 * @brief 跨后端可移植量化 GEMV 语义原语（k_gemv_q8）的代码生成片段
 *
 * 语义：
 *   k_gemv_q8(x, wq, sc, y, N, K, work)
 *   - x[K]：激活向量，类型 T（FLOAT32 / FLOAT16 / BFLOAT16）
 *   - wq[N][ceil(K/4)]：每行 INT8 权重，每 4 个有符号 8 位整数打包在一个
 *     unsigned int 中（低字节在前），行步长 kw = (K + 3) / 4
 *   - sc[N][ceil(K/32)]：float，每 32 个 K 元素共享一个缩放系数
 *   - y[N]：输出向量，类型 T
 *   - work：块内归约工作区，至少 256 个 float（使用端用
 *     ACE_SHARED(float, work, 256) 声明）
 *   - 启动配置：ace_launch_gemv_q8(N)，即 grid=(N,1,1), block=(256,1,1)
 *
 * 每个 block 计算一个输出行；线程沿 K 方向跨步累加，再用 k_reduce_sum
 * 做块内归约。CUDA/HIP/OpenCL 使用 C 风格强转，Vulkan GLSL 使用构造函数。
 */
#ifndef ACE_GEMV_DSL_H
#define ACE_GEMV_DSL_H

static const char* ACE_GEMV_Q8_DSL_C =
    "#define k_gemv_q8(x, wq, sc, y, N, K, work) do { \\\n"
    "    int _acegN = (int)(N); int _acegK = (int)(K); \\\n"
    "    int _acegRow = BID_X; \\\n"
    "    if (_acegRow < _acegN) { \\\n"
    "        int _acegKw = (_acegK + 3) >> 2; \\\n"
    "        int _acegScw = (_acegK + 31) >> 5; \\\n"
    "        float _acegSum = 0.0f; \\\n"
    "        for (int _acegk = LID; _acegk < _acegK; _acegk += BSIZE) { \\\n"
    "            unsigned int _acegw = (wq)[_acegRow * _acegKw + (_acegk >> 2)]; \\\n"
    "            int _acegq = (int)((_acegw >> ((_acegk & 3) * 8)) & 0xFFu); \\\n"
    "            if (_acegq >= 128) _acegq -= 256; \\\n"
    "            float _acegsc = (sc)[_acegRow * _acegScw + (_acegk >> 5)]; \\\n"
    "            _acegSum += k_to_float((x)[_acegk]) * (float)_acegq * _acegsc; \\\n"
    "        } \\\n"
    "        k_reduce_sum(_acegSum, work); \\\n"
    "        if (LID == 0) (y)[_acegRow] = k_from_float(work[0]); \\\n"
    "    } \\\n"
    "} while(0)\n";

static const char* ACE_GEMV_Q8_DSL_GLSL =
    "#define k_gemv_q8(x, wq, sc, y, N, K, work) do { \\\n"
    "    int _acegN = int(N); int _acegK = int(K); \\\n"
    "    int _acegRow = BID_X; \\\n"
    "    if (_acegRow < _acegN) { \\\n"
    "        int _acegKw = (_acegK + 3) >> 2; \\\n"
    "        int _acegScw = (_acegK + 31) >> 5; \\\n"
    "        float _acegSum = 0.0; \\\n"
    "        for (int _acegk = LID; _acegk < _acegK; _acegk += BSIZE) { \\\n"
    "            uint _acegw = (wq)[_acegRow * _acegKw + (_acegk >> 2)]; \\\n"
    "            uint _acegsh = uint((_acegk & 3) * 8); \\\n"
    "            int _acegq = int((_acegw >> _acegsh) & 0xFFu); \\\n"
    "            if (_acegq >= 128) _acegq -= 256; \\\n"
    "            float _acegsc = (sc)[_acegRow * _acegScw + (_acegk >> 5)]; \\\n"
    "            _acegSum += k_to_float((x)[_acegk]) * float(_acegq) * _acegsc; \\\n"
    "        } \\\n"
    "        k_reduce_sum(_acegSum, work); \\\n"
    "        if (LID == 0) (y)[_acegRow] = k_from_float(work[0]); \\\n"
    "    } \\\n"
    "} while(false)\n";

#endif /* ACE_GEMV_DSL_H */
