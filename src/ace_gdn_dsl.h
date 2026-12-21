/**
 * @file ace_gdn_dsl.h
 * @brief Cross-backend GDN (gated delta net) step semantic primitive.
 *
 * Why a k_xxx primitive (not a plain ACE_KERNEL): the portable custom-kernel
 * form keeps a whole S-column of state in registers (float s[128] per thread),
 * which spills on CUDA/HIP at Qwen4's S=128.  The fast form splits the S rows
 * into row-groups that reduce through shared memory, and the block geometry
 * (wave32 on CUDA, wave64 on gfx906) is a compile-time, backend-specific
 * choice -- something a single portable custom kernel cannot specialize.  So
 * the use-side stays one source line (k_gdn_step(...)) and each backend
 * injects its own specialized DSL below.
 *
 * Geometry (fixed, mirrors Strata gdn_rec_cols_kernel):
 *   CB = 32   value columns per block (contiguous j -> coalesced state loads)
 *   RG = 8    row-groups per block; each thread holds S/RG state rows
 *   block = (RG, CB) = 256 threads;  grid = (h_v, ceil(S/CB))
 *   ACE_GDN_WORK = RG*CB = 256 floats of shared reduction scratch
 *
 * State layout (i, h, j) with j fastest: state[(i*h_v+h)*S+j].  Per value
 * head h, qh = h/(h_v/h_k) (pair_mode 0, Qwen4 grouped) or h%h_k (mode 1).
 * Recurrence order (decay BEFORE rank-1, readout from updated state):
 *   sk[j] = sum_i (g*state[i][j]) * k[i]
 *   d[j]  = (v[j] - sk[j]) * beta
 *   state[i][j] = g*state[i][j] + k[i]*d[j]
 *   o[j]  = sum_i state[i][j] * q[i] * rsqrt(S)
 */
#ifndef ACE_GDN_DSL_H
#define ACE_GDN_DSL_H

#define ACE_GDN_CB 32
#define ACE_GDN_RG 8
#define ACE_GDN_WORK 256

/* CUDA / HIP / OpenCL share the same row-group body.  Backend-specific tokens
 * are supplied by the GEMM prefix macros already injected by each backend:
 *   ACE_GEMM_SYNC  - barrier
 *   ACE_GEMM_GLOBAL - address-space qualifier for pointers
 * All state math is FP32; q/k/v are T (converted via k_to_float); gate/beta
 * are float; state is float; o is T.  work[] is caller-declared shared scratch.
 * Parameters named with _acegd prefix to avoid collisions with user code. */
static const char* ACE_GDN_STEP_DSL =
    "#define k_gdn_step(Q_, K_, V_, G_, B_, S_, O_, Slen_, hk_, hv_, pm_, work_) do { \\\n"
    "    const ACE_GEMM_GLOBAL T* _acegdQ = (Q_); \\\n"
    "    const ACE_GEMM_GLOBAL T* _acegdK = (K_); \\\n"
    "    const ACE_GEMM_GLOBAL T* _acegdV = (V_); \\\n"
    "    const ACE_GEMM_GLOBAL float* _acegdG = (G_); \\\n"
    "    const ACE_GEMM_GLOBAL float* _acegdBe = (B_); \\\n"
    "    ACE_GEMM_GLOBAL float* _acegdSp = (S_); \\\n"
    "    ACE_GEMM_GLOBAL T* _acegdO = (O_); \\\n"
    "    float* _acegdRed = (work_); \\\n"
    "    int _acegdS = (int)(Slen_), _acegdHK = (int)(hk_), _acegdHV = (int)(hv_); \\\n"
    "    int _acegdHead = BID_X; \\\n"
    "    int _acegdCol = BID_Y * 32 + LID_X; \\\n"
    "    int _acegdRg = LID_Y; \\\n"
    "    int _acegdQh = ((pm_) == 0) ? (_acegdHead / (_acegdHV / _acegdHK)) : (_acegdHead % _acegdHK); \\\n"
    "    int _acegdRpg = (_acegdS + 7) / 8; /* rows per group, <= 16 for S<=128 */ \\\n"
    "    float _acegdState[16]; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        _acegdState[_acegdr] = (_acegdi < _acegdS && _acegdCol < _acegdS) \\\n"
    "            ? _acegdSp[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] : 0.0f; \\\n"
    "    } \\\n"
    "    float _acegdg = kexp(_acegdG[_acegdHead]); \\\n"
    "    float _acegdb = _acegdBe[_acegdHead]; \\\n"
    "    float _acegdSk = 0.0f; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        if (_acegdi < _acegdS && _acegdCol < _acegdS) \\\n"
    "            _acegdSk += (_acegdState[_acegdr] * _acegdg) * k_to_float(_acegdK[_acegdQh * _acegdS + _acegdi]); \\\n"
    "    } \\\n"
    "    _acegdRed[_acegdRg * 32 + LID_X] = _acegdSk; \\\n"
    "    ACE_GEMM_SYNC; \\\n"
    "    /* Each row-group recomputes the same delta instead of broadcasting it\n"
    "     * through slot 0: fewer barriers and no write/read reuse of one slot\n"
    "     * (llvmpipe's GLSL barrier implementation is sensitive to that). */ \\\n"
    "    float _acegdTot = 0.0f; \\\n"
    "    for (int _acegdrg = 0; _acegdrg < 8; _acegdrg++) _acegdTot += _acegdRed[_acegdrg * 32 + LID_X]; \\\n"
    "    float _acegdDv = (_acegdCol < _acegdS) \\\n"
    "        ? (k_to_float(_acegdV[_acegdHead * _acegdS + _acegdCol]) - _acegdTot) * _acegdb : 0.0f; \\\n"
    "    float _acegdOv = 0.0f; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        if (_acegdi < _acegdS && _acegdCol < _acegdS) { \\\n"
    "            float _acegdKk = k_to_float(_acegdK[_acegdQh * _acegdS + _acegdi]); \\\n"
    "            float _acegdSi = _acegdState[_acegdr] * _acegdg + _acegdKk * _acegdDv; \\\n"
    "            _acegdSp[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] = _acegdSi; \\\n"
    "            _acegdOv += _acegdSi * k_to_float(_acegdQ[_acegdQh * _acegdS + _acegdi]); \\\n"
    "        } \\\n"
    "    } \\\n"
    "    _acegdRed[_acegdRg * 32 + LID_X] = _acegdOv; \\\n"
    "    ACE_GEMM_SYNC; \\\n"
    "    if (_acegdRg == 0 && _acegdCol < _acegdS) { \\\n"
    "        float _acegdTot = 0.0f; \\\n"
    "        for (int _acegdrg = 0; _acegdrg < 8; _acegdrg++) _acegdTot += _acegdRed[_acegdrg * 32 + LID_X]; \\\n"
    "        _acegdO[_acegdHead * _acegdS + _acegdCol] = k_from_float(_acegdTot * krsqrt((float)_acegdS)); \\\n"
    "    } \\\n"
    "} while(0)\n";

/* Vulkan GLSL variant: GLSL has no address-space qualifier in the DSL (buffers
 * are declared by the translator from the pointer parameter types), so strip
 * ACE_GEMM_GLOBAL.  The reduction and recurrence body is otherwise identical. */
static const char* ACE_GDN_STEP_DSL_VK =
    "#define k_gdn_step(Q_, K_, V_, G_, B_, S_, O_, Slen_, hk_, hv_, pm_, work_) do { \\\n"
    "    int _acegdS = int(Slen_), _acegdHK = int(hk_), _acegdHV = int(hv_); \\\n"
    "    int _acegdHead = BID_X; \\\n"
    "    int _acegdCol = BID_Y * 32 + LID_X; \\\n"
    "    int _acegdRg = LID_Y; \\\n"
    "    int _acegdQh = (pm_ == 0) ? (_acegdHead / (_acegdHV / _acegdHK)) : (_acegdHead % _acegdHK); \\\n"
    "    int _acegdRpg = (_acegdS + 7) / 8; \\\n"
    "    float _acegdState[16]; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        _acegdState[_acegdr] = (_acegdi < _acegdS && _acegdCol < _acegdS) \\\n"
    "            ? (S_)[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] : 0.0; \\\n"
    "    } \\\n"
    "    float _acegdg = kexp((G_)[_acegdHead]); \\\n"
    "    float _acegdb = (B_)[_acegdHead]; \\\n"
    "    float _acegdSk = 0.0; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        if (_acegdi < _acegdS && _acegdCol < _acegdS) \\\n"
    "            _acegdSk += (_acegdState[_acegdr] * _acegdg) * k_to_float((K_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "    } \\\n"
    "    (work_)[_acegdRg * 32 + LID_X] = _acegdSk; \\\n"
    "    BARRIER(); \\\n"
    "    float _acegdTot = 0.0; \\\n"
    "    for (int _acegdrg = 0; _acegdrg < 8; _acegdrg++) _acegdTot += (work_)[_acegdrg * 32 + LID_X]; \\\n"
    "    float _acegdDv = (_acegdCol < _acegdS) \\\n"
    "        ? (k_to_float((V_)[_acegdHead * _acegdS + _acegdCol]) - _acegdTot) * _acegdb : 0.0; \\\n"
    "    float _acegdOv = 0.0; \\\n"
    "    for (int _acegdr = 0; _acegdr < _acegdRpg; _acegdr++) { \\\n"
    "        int _acegdi = _acegdRg * _acegdRpg + _acegdr; \\\n"
    "        if (_acegdi < _acegdS && _acegdCol < _acegdS) { \\\n"
    "            float _acegdKk = k_to_float((K_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "            float _acegdSi = _acegdState[_acegdr] * _acegdg + _acegdKk * _acegdDv; \\\n"
    "            (S_)[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] = _acegdSi; \\\n"
    "            _acegdOv += _acegdSi * k_to_float((Q_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "        } \\\n"
    "    } \\\n"
    "    (work_)[_acegdRg * 32 + LID_X] = _acegdOv; \\\n"
    "    BARRIER(); \\\n"
    "    if (_acegdRg == 0 && _acegdCol < _acegdS) { \\\n"
    "        float _acegdTot = 0.0; \\\n"
    "        for (int _acegdrg = 0; _acegdrg < 8; _acegdrg++) _acegdTot += (work_)[_acegdrg * 32 + LID_X]; \\\n"
    "        (O_)[_acegdHead * _acegdS + _acegdCol] = k_from_float(_acegdTot * krsqrt(float(_acegdS))); \\\n"
    "    } \\\n"
    "} while(false)\n";  /* GLSL requires a bool condition; C's while(0) is invalid. */

/* Software Vulkan renderers (llvmpipe/softpipe/SwiftShader/lavapipe) have
 * observed incorrect shared-memory reduction results for the row-group form
 * above.  They are already CPU-backed, so use the simple, barrier-free
 * one-thread-per-column form there.  The use-side source is unchanged. */
static const char* ACE_GDN_STEP_DSL_VK_SERIAL =
    "#define k_gdn_step(Q_, K_, V_, G_, B_, S_, O_, Slen_, hk_, hv_, pm_, work_) do { \\\n"
    "    int _acegdS = int(Slen_), _acegdHK = int(hk_), _acegdHV = int(hv_); \\\n"
    "    int _acegdHead = BID_X; \\\n"
    "    int _acegdCol = BID_Y * 32 + LID_X; \\\n"
    "    if (LID_Y == 0 && _acegdHead < _acegdHV && _acegdCol < _acegdS) { \\\n"
    "        int _acegdQh = (pm_ == 0) \\\n"
    "            ? (_acegdHead / (_acegdHV / _acegdHK)) : (_acegdHead % _acegdHK); \\\n"
    "        float _acegdg = kexp((G_)[_acegdHead]); \\\n"
    "        float _acegdb = (B_)[_acegdHead]; \\\n"
    "        float _acegdSk = 0.0; \\\n"
    "        for (int _acegdi = 0; _acegdi < _acegdS; _acegdi++) { \\\n"
    "            _acegdSk += ((S_)[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] * _acegdg) \\\n"
    "                * k_to_float((K_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "        } \\\n"
    "        float _acegdD = (k_to_float((V_)[_acegdHead * _acegdS + _acegdCol]) - _acegdSk) * _acegdb; \\\n"
    "        float _acegdOv = 0.0; \\\n"
    "        for (int _acegdi = 0; _acegdi < _acegdS; _acegdi++) { \\\n"
    "            float _acegdKk = k_to_float((K_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "            float _acegdSi = (S_)[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] * _acegdg \\\n"
    "                + _acegdKk * _acegdD; \\\n"
    "            (S_)[((_acegdi * _acegdHV) + _acegdHead) * _acegdS + _acegdCol] = _acegdSi; \\\n"
    "            _acegdOv += _acegdSi * k_to_float((Q_)[_acegdQh * _acegdS + _acegdi]); \\\n"
    "        } \\\n"
    "        (O_)[_acegdHead * _acegdS + _acegdCol] = k_from_float(_acegdOv * krsqrt(float(_acegdS))); \\\n"
    "    } \\\n"
    "} while(false)\n";

#endif /* ACE_GDN_DSL_H */
