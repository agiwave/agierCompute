/**
 * @file ace_gemv_dsl.h
 * @brief 跨后端可移植量化 GEMV 语义原语（k_gemv_q8）的代码生成片段
 *
 * 语义：k_gemv_q8(x, wq, sc, y, N, K, work)
 *   - x[K]：激活向量，类型 T（FLOAT32 / FLOAT16 / BFLOAT16）
 *   - wq[N][ceil(K/4)]：每行 INT8 权重，每 4 个有符号 8 位整数打包在一个
 *     unsigned int 中（低字节在前），行步长 kw = (K + 3) / 4
 *   - sc[N][ceil(K/32)]：float，每 32 个 K 元素共享一个缩放系数，
 *     行步长 scw = (K + 31) / 32
 *   - y[N]：输出向量，类型 T
 *   - work：块内归约工作区，至少 256 个 float（使用端用
 *     ACE_SHARED(float, work, 256) 声明）
 *   - 启动配置：ace_launch_gemv_q8(N)，即 grid=(N,1,1), block=(256,1,1)
 *
 * 实现要点：
 *   - 每线程一次读取一个打包字（4 个权重），同时读 4 个连续 x 与 1 个缩放，
 *     避免 4 个线程重复读取同一个字，并减少循环次数。
 *   - CUDA/HIP/OpenCL 若 wave/subgroup 大小 >= 32，用 shuffle 做块内归约，
 *     只需 1 次块屏障；否则（wave=1 等）回退到 k_reduce_sum。
 *   - Vulkan GLSL 统一走 k_reduce_sum（Intel 子组布局下 shuffle 归约不可靠）。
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
    "        for (int _acegW = LID; _acegW < _acegKw; _acegW += BSIZE) { \\\n"
    "            int _acegBase = _acegW << 2; \\\n"
    "            unsigned int _acegP = (wq)[_acegRow * _acegKw + _acegW]; \\\n"
    "            float _acegSc = (sc)[_acegRow * _acegScw + (_acegBase >> 5)]; \\\n"
    "            if (_acegBase + 3 < _acegK) { \\\n"
    "                int _acegQ0 = (int)((_acegP >> 0) & 255u); \\\n"
    "                if (_acegQ0 >= 128) _acegQ0 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 0]) * (float)_acegQ0; \\\n"
    "                int _acegQ1 = (int)((_acegP >> 8) & 255u); \\\n"
    "                if (_acegQ1 >= 128) _acegQ1 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 1]) * (float)_acegQ1; \\\n"
    "                int _acegQ2 = (int)((_acegP >> 16) & 255u); \\\n"
    "                if (_acegQ2 >= 128) _acegQ2 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 2]) * (float)_acegQ2; \\\n"
    "                int _acegQ3 = (int)((_acegP >> 24) & 255u); \\\n"
    "                if (_acegQ3 >= 128) _acegQ3 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 3]) * (float)_acegQ3; \\\n"
    "            } else { \\\n"
    "                for (int _acegB = 0; _acegB < 4; _acegB += 1) { \\\n"
    "                    int _acegKk = _acegBase + _acegB; \\\n"
    "                    if (_acegKk < _acegK) { \\\n"
    "                        int _acegQ = (int)((_acegP >> (_acegB * 8)) & 255u); \\\n"
    "                        if (_acegQ >= 128) _acegQ -= 256; \\\n"
    "                        _acegSum += k_to_float((x)[_acegKk]) * (float)_acegQ; \\\n"
    "                    } \\\n"
    "                } \\\n"
    "            } \\\n"
    "            _acegSum *= _acegSc; \\\n"
    "        } \\\n"
    "        int _acegWs = k_wave_size(); \\\n"
    "        if (_acegWs >= 32) { \\\n"
    "            if (_acegWs >= 64) _acegSum += k_shuffle_down(_acegSum, 32); \\\n"
    "            if (_acegWs >= 32) _acegSum += k_shuffle_down(_acegSum, 16); \\\n"
    "            if (_acegWs >= 16) _acegSum += k_shuffle_down(_acegSum, 8); \\\n"
    "            if (_acegWs >= 8) _acegSum += k_shuffle_down(_acegSum, 4); \\\n"
    "            if (_acegWs >= 4) _acegSum += k_shuffle_down(_acegSum, 2); \\\n"
    "            if (_acegWs >= 2) _acegSum += k_shuffle_down(_acegSum, 1); \\\n"
    "            int _acegWid = LID / _acegWs; \\\n"
    "            if ((LID % _acegWs) == 0) work[_acegWid] = _acegSum; \\\n"
    "            BARRIER(); \\\n"
    "            if (LID == 0) { \\\n"
    "                int _acegNw = (BSIZE + _acegWs - 1) / _acegWs; \\\n"
    "                float _acegT = work[0]; \\\n"
    "                for (int _acegI = 1; _acegI < _acegNw; _acegI++) _acegT += work[_acegI]; \\\n"
    "                (y)[_acegRow] = k_from_float(_acegT); \\\n"
    "            } \\\n"
    "        } else { \\\n"
    "            k_reduce_sum(_acegSum, work); \\\n"
    "            if (LID == 0) (y)[_acegRow] = k_from_float(work[0]); \\\n"
    "        } \\\n"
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
    "        for (int _acegW = LID; _acegW < _acegKw; _acegW += BSIZE) { \\\n"
    "            int _acegBase = _acegW << 2; \\\n"
    "            uint _acegP = (wq)[_acegRow * _acegKw + _acegW]; \\\n"
    "            float _acegSc = (sc)[_acegRow * _acegScw + (_acegBase >> 5)]; \\\n"
    "            if (_acegBase + 3 < _acegK) { \\\n"
    "                int _acegQ0 = int((_acegP >> 0u) & 255u); \\\n"
    "                if (_acegQ0 >= 128) _acegQ0 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 0]) * float(_acegQ0); \\\n"
    "                int _acegQ1 = int((_acegP >> 8u) & 255u); \\\n"
    "                if (_acegQ1 >= 128) _acegQ1 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 1]) * float(_acegQ1); \\\n"
    "                int _acegQ2 = int((_acegP >> 16u) & 255u); \\\n"
    "                if (_acegQ2 >= 128) _acegQ2 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 2]) * float(_acegQ2); \\\n"
    "                int _acegQ3 = int((_acegP >> 24u) & 255u); \\\n"
    "                if (_acegQ3 >= 128) _acegQ3 -= 256; \\\n"
    "                _acegSum += k_to_float((x)[_acegBase + 3]) * float(_acegQ3); \\\n"
    "            } else { \\\n"
    "                for (int _acegB = 0; _acegB < 4; _acegB += 1) { \\\n"
    "                    int _acegKk = _acegBase + _acegB; \\\n"
    "                    if (_acegKk < _acegK) { \\\n"
    "                        int _acegQ = int((_acegP >> uint(_acegB * 8)) & 255u); \\\n"
    "                        if (_acegQ >= 128) _acegQ -= 256; \\\n"
    "                        _acegSum += k_to_float((x)[_acegKk]) * float(_acegQ); \\\n"
    "                    } \\\n"
    "                } \\\n"
    "            } \\\n"
    "            _acegSum *= _acegSc; \\\n"
    "        } \\\n"
    "        k_reduce_sum(_acegSum, work); \\\n"
    "        if (LID == 0) (y)[_acegRow] = k_from_float(work[0]); \\\n"
    "    } \\\n"
    "} while(false)\n";

#endif /* ACE_GEMV_DSL_H */
