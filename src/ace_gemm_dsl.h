/**
 * @file ace_gemm_dsl.h
 * @brief 跨后端可移植 tiled GEMM 语义原语（k_gemm_tile）的代码生成片段
 *
 * 设计目标：使用端只写一份内核代码，调用语义化原语 k_gemm_tile 完成
 * 一个 64x64 输出块的计算；各后端自动生成各自实现。
 *
 * 约定（与 include/ace.h 中 ACE_GEMM_TILE_M/N/K 一致）：
 *   - 输出块 BM=64, BN=64；K 方向分块 BK=16
 *   - 启动配置由 ace_launch_gemm(M, N) 给出：block=(16,16,1), BSIZE=256
 *   - 每线程 4x4 寄存器块（16 个 FP32 累加器）
 *   - 线程块内坐标映射采用交错布局：行 = ty + i*16，列 = tx + j*16，
 *     使共享内存访问在一个 wave 内无 bank 冲突
 *   - A 共享块按 [64][17] 行主序存放（行步长 17，避免 bank 冲突）
 *   - grid.x = ceil(N/64)（N 方向块），grid.y = ceil(M/64)（M 方向块）
 *   - C[M,N] = A[M,K] * B（tb=0 时 B[K,N]，tb!=0 时 B[N,K]^T）
 *   - 内部 FP32 累加，写回时转换为 T
 *   - 工作组内所有线程必须同时调用
 *
 * 本文件中的宏体由后端在生成代码时注入，后端需先定义：
 *   ACE_GEMM_SHARED  - 共享内存限定符（__shared__ / __local）
 *   ACE_GEMM_SYNC    - 工作组屏障（__syncthreads() / barrier(CLK_LOCAL_MEM_FENCE)）
 *   ACE_GEMM_OPEN    - 宏起始作用域（CUDA/HIP: do {；OpenCL: 空，__local 必须在
 *                      内核函数最外层作用域声明）
 *   ACE_GEMM_CLOSE   - 宏结束作用域（CUDA/HIP: } while(0)；OpenCL: 空）
 */
#ifndef ACE_GEMM_DSL_H
#define ACE_GEMM_DSL_H

static const char* ACE_GEMM_DSL_GPU =
    "#define k_gemm_tile(A_, B_, C_, M_, N_, K_, lda_, ldb_, ldc_, tb_) \\\n"
    "    ACE_GEMM_OPEN \\\n"
    "    const T* _acegA = (A_); const T* _acegB = (B_); T* _acegC = (C_); \\\n"
    "    int _acegM = (int)(M_), _acegN = (int)(N_), _acegK = (int)(K_); \\\n"
    "    int _acegLda = (int)(lda_), _acegLdb = (int)(ldb_), _acegLdc = (int)(ldc_); \\\n"
    "    int _acegTb = (int)(tb_); \\\n"
    "    ACE_GEMM_SHARED T _acegAs[64 * 16]; \\\n"
    "    ACE_GEMM_SHARED T _acegBs[16 * 64]; \\\n"
    "    int _acegLid = LID; \\\n"
    "    int _acegX = _acegLid & 15; \\\n"
    "    int _acegY = _acegLid >> 4; \\\n"
    "    int _acegBm = BID_Y * 64; \\\n"
    "    int _acegBn = BID_X * 64; \\\n"
    "    float _acegAcc[4][4]; \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) _acegAcc[_acegi][_acegj] = 0.0f; \\\n"
    "    for (int _acegk0 = 0; _acegk0 < _acegK; _acegk0 += 16) { \\\n"
    "        for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "            int _acegix = _acegLid + _acege * 256; \\\n"
    "            int _acegr = _acegix >> 4; int _acegc = _acegix & 15; \\\n"
    "            int _aceggm = _acegBm + _acegr; int _aceggk = _acegk0 + _acegc; \\\n"
    "            _acegAs[_acegr * 16 + _acegc] = \\\n"
    "                (_aceggm < _acegM && _aceggk < _acegK) \\\n"
    "                    ? _acegA[_aceggm * _acegLda + _aceggk] : K_ZERO; \\\n"
    "        } \\\n"
    "        if (_acegTb) { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = _acegLid + _acege * 256; \\\n"
    "                int _acegcn = _acegix >> 4; int _acegrk = _acegix & 15; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) \\\n"
    "                    _acegv = _acegB[_aceggn * _acegLdb + _aceggk]; \\\n"
    "                _acegBs[_acegrk * 64 + _acegcn] = _acegv; \\\n"
    "            } \\\n"
    "        } else { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = _acegLid + _acege * 256; \\\n"
    "                int _acegrk = _acegix >> 6; int _acegcn = _acegix & 63; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) \\\n"
    "                    _acegv = _acegB[_aceggk * _acegLdb + _aceggn]; \\\n"
    "                _acegBs[_acegrk * 64 + _acegcn] = _acegv; \\\n"
    "            } \\\n"
    "        } \\\n"
    "        ACE_GEMM_SYNC; \\\n"
    "        ACE_GEMM_UNROLL \\\n"
    "        for (int _acegkk = 0; _acegkk < 16; _acegkk++) { \\\n"
    "            float _acega[4], _acegb[4]; \\\n"
    "            for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "                _acega[_acegi] = k_to_float(_acegAs[(_acegY * 4 + _acegi) * 16 + _acegkk]); \\\n"
    "            for (int _acegj = 0; _acegj < 4; _acegj++) \\\n"
    "                _acegb[_acegj] = k_to_float(_acegBs[_acegkk * 64 + (_acegX * 4 + _acegj)]); \\\n"
    "            for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "                for (int _acegj = 0; _acegj < 4; _acegj++) \\\n"
    "                    _acegAcc[_acegi][_acegj] += _acega[_acegi] * _acegb[_acegj]; \\\n"
    "        } \\\n"
    "        ACE_GEMM_SYNC; \\\n"
    "    } \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) { \\\n"
    "            int _aceggm = _acegBm + _acegY * 4 + _acegi; \\\n"
    "            int _aceggn = _acegBn + _acegX * 4 + _acegj; \\\n"
    "            if (_aceggm < _acegM && _aceggn < _acegN) \\\n"
    "                _acegC[_aceggm * _acegLdc + _aceggn] = k_from_float(_acegAcc[_acegi][_acegj]); \\\n"
    "        } \\\n"
    "    ACE_GEMM_CLOSE\n";


/* HIP + FLOAT16 专用路径：使用 gfx906 的 v_dot2_f32_f16 指令（半精度点积，
 * FP32 累加，吞吐约为普通 FP32 FMA 的 2 倍）。
 * 共享内存布局改为按 K 成对连续：
 *   As[64][18]（行主序，18 为偶数保证 half2 4 字节对齐）
 *   Bs[64][18]（按 N 行主序，每行 16 个 K 元素），读取 half2 直接送入 dot2。 */
static const char* ACE_GEMM_DSL_HIP_F16 =
    "#define k_gemm_tile(A_, B_, C_, M_, N_, K_, lda_, ldb_, ldc_, tb_) \\\n"
    "    ACE_GEMM_OPEN \\\n"
    "    const T* _acegA = (A_); const T* _acegB = (B_); T* _acegC = (C_); \\\n"
    "    int _acegM = (int)(M_), _acegN = (int)(N_), _acegK = (int)(K_); \\\n"
    "    int _acegLda = (int)(lda_), _acegLdb = (int)(ldb_), _acegLdc = (int)(ldc_); \\\n"
    "    int _acegTb = (int)(tb_); \\\n"
    "    ACE_GEMM_SHARED T _acegAs[64 * 18]; \\\n"
    "    ACE_GEMM_SHARED T _acegBs[64 * 18]; \\\n"
    "    int _acegLid = LID; \\\n"
    "    int _acegX = _acegLid & 15; \\\n"
    "    int _acegY = _acegLid >> 4; \\\n"
    "    int _acegBm = BID_Y * 64; \\\n"
    "    int _acegBn = BID_X * 64; \\\n"
    "    float _acegAcc[4][4]; \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) _acegAcc[_acegi][_acegj] = 0.0f; \\\n"
    "    for (int _acegk0 = 0; _acegk0 < _acegK; _acegk0 += 16) { \\\n"
    "        for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "            int _acegix = _acegLid + _acege * 256; \\\n"
    "            int _acegr = _acegix >> 4; int _acegc = _acegix & 15; \\\n"
    "            int _aceggm = _acegBm + _acegr; int _aceggk = _acegk0 + _acegc; \\\n"
    "            _acegAs[_acegr * 18 + _acegc] = \\\n"
    "                (_aceggm < _acegM && _aceggk < _acegK) \\\n"
    "                    ? _acegA[_aceggm * _acegLda + _aceggk] : K_ZERO; \\\n"
    "        } \\\n"
    "        if (_acegTb) { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = _acegLid + _acege * 256; \\\n"
    "                int _acegcn = _acegix >> 4; int _acegrk = _acegix & 15; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) \\\n"
    "                    _acegv = _acegB[_aceggn * _acegLdb + _aceggk]; \\\n"
    "                _acegBs[_acegcn * 18 + _acegrk] = _acegv; \\\n"
    "            } \\\n"
    "        } else { \\\n"
    "            for (int _acege = 0; _acege < 4; _acege++) { \\\n"
    "                int _acegix = _acegLid + _acege * 256; \\\n"
    "                int _acegrk = _acegix >> 6; int _acegcn = _acegix & 63; \\\n"
    "                int _aceggk = _acegk0 + _acegrk; int _aceggn = _acegBn + _acegcn; \\\n"
    "                T _acegv = K_ZERO; \\\n"
    "                if (_aceggk < _acegK && _aceggn < _acegN) \\\n"
    "                    _acegv = _acegB[_aceggk * _acegLdb + _aceggn]; \\\n"
    "                _acegBs[_acegcn * 18 + _acegrk] = _acegv; \\\n"
    "            } \\\n"
    "        } \\\n"
    "        ACE_GEMM_SYNC; \\\n"
    "        ACE_GEMM_UNROLL \\\n"
    "        for (int _acegkk = 0; _acegkk < 16; _acegkk += 2) { \\\n"
    "            __half2 _acega2[4], _acegb2[4]; \\\n"
    "            for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "                _acega2[_acegi] = *reinterpret_cast<const __half2*>(&_acegAs[(_acegY * 4 + _acegi) * 18 + _acegkk]); \\\n"
    "            for (int _acegj = 0; _acegj < 4; _acegj++) \\\n"
    "                _acegb2[_acegj] = *reinterpret_cast<const __half2*>(&_acegBs[(_acegX * 4 + _acegj) * 18 + _acegkk]); \\\n"
    "            for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "                for (int _acegj = 0; _acegj < 4; _acegj++) \\\n"
    "                    _acegAcc[_acegi][_acegj] = amd_mixed_dot(_acega2[_acegi], _acegb2[_acegj], _acegAcc[_acegi][_acegj], false); \\\n"
    "        } \\\n"
    "        ACE_GEMM_SYNC; \\\n"
    "    } \\\n"
    "    for (int _acegi = 0; _acegi < 4; _acegi++) \\\n"
    "        for (int _acegj = 0; _acegj < 4; _acegj++) { \\\n"
    "            int _aceggm = _acegBm + _acegY * 4 + _acegi; \\\n"
    "            int _aceggn = _acegBn + _acegX * 4 + _acegj; \\\n"
    "            if (_aceggm < _acegM && _aceggn < _acegN) \\\n"
    "                _acegC[_aceggm * _acegLdc + _aceggn] = k_from_float(_acegAcc[_acegi][_acegj]); \\\n"
    "        } \\\n"
    "    ACE_GEMM_CLOSE\n";

#endif /* ACE_GEMM_DSL_H */
