/* Packed ternary (BitNet b1.58) linear layer for CPUs.
 *
 * Weights: {-1, 0, +1} stored as 2-bit codes c = w + 1 in {0, 1, 2}, 4 per byte.
 * Layout: K is padded to a multiple of the block size BLK (256 with -DTERNARY_WIDE on AVX-512 VNNI, else 128);
 * within each block, byte j (0 <= j < BLK/4) holds the codes of weights j, j+BLK/4, j+BLK/2,
 * j+3BLK/4 in bits 0-1, 2-3, 4-5, 6-7. One vector load of BLK/4 bytes then splits with a
 * shift + mask into four code vectors that line up with four contiguous slices of the int8
 * activations (BLK/4 = the SIMD width in bytes).
 *
 * Activations: per-token absmax int8 (q = round(127 x / max|x|)), exactly as in training.
 * Dot product: sum_k q_k w_k = sum_k q_k c_k - sum_k q_k, where q_k c_k is an unsigned x signed
 * 8-bit product: one `maddubs` instruction per 32 weights on AVX2 (`dpbusd` on AVX-VNNI).
 * On ARM: `sdot` (Armv8.2 dot product, 4 int8 MACs per lane) or `smull` + `sadalp` without it.
 * Weight memory traffic is 2 bits/weight: 16x less than fp32.
 *
 * Threads: with OpenMP (-fopenmp) large layers split their output rows across threads;
 * small ones stay single-threaded because a parallel region costs a few microseconds.
 *
 * Built at import time with the system C compiler (-O3 -march=native); see __init__.py.
 */
#include <stdint.h>
#include <math.h>
#include <string.h>
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(__AVX2__)
#define T_NEON 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(T_NEON)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* 512-bit blocks pay off only for wide layers (K >= ~2048) and double the padding for
 * narrow ones, so they are opt-in: -DTERNARY_WIDE. VNNI CPUs otherwise use 256-bit dpbusd. */
#if defined(TERNARY_WIDE) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define BLK 256
#else
#define BLK 128
#endif
#define CB (BLK / 4) /* code bytes per block */

#if defined(__AVX2__)
static inline int32_t hsum256(__m256i acc) {
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
    return _mm_cvtsi128_si32(s4);
}
#endif

#if BLK == 256
/* AVX-512 VNNI: 64 weights x 64 activations per dpbusd */
#define VEC __m512i
#define VZERO() _mm512_setzero_si512()
#define VLOAD(p) _mm512_loadu_si512((const void *)(p))
#define VCODE(v, i) _mm512_and_si512(_mm512_srli_epi16(v, 2 * (i)), _mm512_set1_epi8(3))
#define VDOT(acc, c, x) acc = _mm512_dpbusd_epi32(acc, c, x)
#define VHSUM(acc) _mm512_reduce_add_epi32(acc)
#elif defined(__AVX2__)
#define VEC __m256i
#define VZERO() _mm256_setzero_si256()
#define VLOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define VCODE(v, i) _mm256_and_si256(_mm256_srli_epi16(v, 2 * (i)), _mm256_set1_epi8(3))
#if defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
#define VDOT(acc, c, x) acc = _mm256_dpbusd_epi32(acc, c, x)
#else
/* |c * q| <= 2 * 128 and pair sums <= 512: no int16 saturation in maddubs */
#define VDOT(acc, c, x) acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(c, x), _mm256_set1_epi16(1)))
#endif
#define VHSUM(acc) hsum256(acc)
#endif

#ifdef VEC
#define TILED 1
/* R tokens (rows of q, stride ldq) against one weight row: codes unpacked once, reused R times. */
#define DEFINE_DOT(R)                                                                           \
static inline void dot_rows##R(const uint8_t *w, const int8_t *q, int64_t ldq, int nblk, int32_t *out) { \
    VEC acc[R];                                                                                 \
    for (int r = 0; r < R; r++) acc[r] = VZERO();                                               \
    for (int b = 0; b < nblk; b++) {                                                            \
        VEC v = VLOAD(w + CB * b);                                                              \
        for (int i = 0; i < 4; i++) {                                                           \
            VEC c = VCODE(v, i);                                                                \
            const int8_t *qb = q + BLK * b + CB * i;                                            \
            for (int r = 0; r < R; r++) VDOT(acc[r], c, VLOAD(qb + r * ldq));                   \
        }                                                                                       \
    }                                                                                           \
    for (int r = 0; r < R; r++) out[r] = VHSUM(acc[r]);                                         \
}
DEFINE_DOT(1)

/* 2 weight rows x 4 tokens: each activation load feeds two dot products. */
static inline void dot_tile2x4(const uint8_t *w0, const uint8_t *w1, const int8_t *q, int64_t ldq, int nblk,
                               int32_t *o0, int32_t *o1) {
    VEC a[4], b[4];
    for (int r = 0; r < 4; r++) { a[r] = VZERO(); b[r] = VZERO(); }
    for (int blk = 0; blk < nblk; blk++) {
        VEC v0 = VLOAD(w0 + CB * blk), v1 = VLOAD(w1 + CB * blk);
        for (int i = 0; i < 4; i++) {
            VEC c0 = VCODE(v0, i), c1 = VCODE(v1, i);
            const int8_t *qb = q + BLK * blk + CB * i;
            for (int r = 0; r < 4; r++) {
                VEC x = VLOAD(qb + r * ldq);
                VDOT(a[r], c0, x);
                VDOT(b[r], c1, x);
            }
        }
    }
    for (int r = 0; r < 4; r++) { o0[r] = VHSUM(a[r]); o1[r] = VHSUM(b[r]); }
}
#elif defined(T_NEON)
/* NEON: a 128-weight block is 32 code bytes = two 16-byte vectors; code slice i of each half
 * lines up with activations [32i, 32i+16) and [32i+16, 32i+32). Codes (0..2) fit signed int8. */
#define TILED 1
#if defined(__ARM_FEATURE_DOTPROD)
#define NDOT(acc, c, x) acc = vdotq_s32(acc, c, x)
#else
static inline int32x4_t ndot_fallback(int32x4_t acc, int8x16_t c, int8x16_t x) {
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(c), vget_low_s8(x)));
    return vpadalq_s16(acc, vmull_high_s8(c, x));
}
#define NDOT(acc, c, x) acc = ndot_fallback(acc, c, x)
#endif
#define NCODE(v, i) vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8_var(v, i), vdupq_n_u8(3)))
static inline uint8x16_t vshrq_n_u8_var(uint8x16_t v, int i) {
    switch (i) { case 0: return v; case 1: return vshrq_n_u8(v, 2); case 2: return vshrq_n_u8(v, 4); default: return vshrq_n_u8(v, 6); }
}

static inline void dot_rows1(const uint8_t *w, const int8_t *q, int64_t ldq, int nblk, int32_t *out) {
    (void)ldq;
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    for (int b = 0; b < nblk; b++) {
        uint8x16_t v0 = vld1q_u8(w + CB * b), v1 = vld1q_u8(w + CB * b + 16);
        const int8_t *qb = q + BLK * b;
        for (int i = 0; i < 4; i++) {
            NDOT(a0, NCODE(v0, i), vld1q_s8(qb + CB * i));
            NDOT(a1, NCODE(v1, i), vld1q_s8(qb + CB * i + 16));
        }
    }
    *out = vaddvq_s32(vaddq_s32(a0, a1));
}

static inline void dot_tile2x4(const uint8_t *w0, const uint8_t *w1, const int8_t *q, int64_t ldq, int nblk,
                               int32_t *o0, int32_t *o1) {
    int32x4_t a[4], b[4];
    for (int r = 0; r < 4; r++) { a[r] = vdupq_n_s32(0); b[r] = vdupq_n_s32(0); }
    for (int blk = 0; blk < nblk; blk++) {
        for (int h = 0; h < 2; h++) {
            uint8x16_t v0 = vld1q_u8(w0 + CB * blk + 16 * h), v1 = vld1q_u8(w1 + CB * blk + 16 * h);
            for (int i = 0; i < 4; i++) {
                int8x16_t c0 = NCODE(v0, i), c1 = NCODE(v1, i);
                const int8_t *qb = q + BLK * blk + CB * i + 16 * h;
                for (int r = 0; r < 4; r++) {
                    int8x16_t x = vld1q_s8(qb + r * ldq);
                    NDOT(a[r], c0, x);
                    NDOT(b[r], c1, x);
                }
            }
        }
    }
    for (int r = 0; r < 4; r++) { o0[r] = vaddvq_s32(a[r]); o1[r] = vaddvq_s32(b[r]); }
}
#else
static inline void dot_rows1(const uint8_t *w, const int8_t *q, int64_t ldq, int nblk, int32_t *out) {
    (void)ldq;
    int32_t acc = 0;
    for (int b = 0; b < nblk; b++) {
        const uint8_t *wb = w + CB * b;
        const int8_t *qb = q + BLK * b;
        for (int j = 0; j < CB; j++) {
            uint8_t v = wb[j];
            acc += (int32_t)(v & 3) * qb[j] + (int32_t)((v >> 2) & 3) * qb[j + CB]
                 + (int32_t)((v >> 4) & 3) * qb[j + 2 * CB] + (int32_t)((v >> 6) & 3) * qb[j + 3 * CB];
        }
    }
    *out = acc;
}
#endif

/* RMSNorm (optional) + per-token absmax int8 quantisation of one row. */
static void quantize_row(const float *xm, int K, int Kp, const float *norm_w, float eps, float *xs,
                         int8_t *qm, float wscale, int32_t *qsum, float *oscale) {
    int k = 0;
    if (norm_w) {
        float ss = 0.f;
#if defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        for (; k + 8 <= K; k += 8) { __m256 v = _mm256_loadu_ps(xm + k); acc = _mm256_fmadd_ps(v, v, acc); }
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        h = _mm_add_ps(h, _mm_movehl_ps(h, h)); h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
        ss = _mm_cvtss_f32(h);
#elif defined(T_NEON)
        float32x4_t acc = vdupq_n_f32(0.f);
        for (; k + 4 <= K; k += 4) { float32x4_t v = vld1q_f32(xm + k); acc = vfmaq_f32(acc, v, v); }
        ss = vaddvq_f32(acc);
#endif
        for (; k < K; k++) ss += xm[k] * xm[k];
        const float r = 1.0f / sqrtf(ss / K + eps);
        for (k = 0; k < K; k++) xs[k] = xm[k] * r * norm_w[k];
        xm = xs;
    }
    float amax = 1e-5f;
    k = 0;
#if defined(__AVX2__)
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 mx = _mm256_set1_ps(1e-5f);
    for (; k + 8 <= K; k += 8) mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign, _mm256_loadu_ps(xm + k)));
    float tmp[8];
    _mm256_storeu_ps(tmp, mx);
    for (int i = 0; i < 8; i++) if (tmp[i] > amax) amax = tmp[i];
#elif defined(T_NEON)
    float32x4_t mx = vdupq_n_f32(1e-5f);
    for (; k + 4 <= K; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(xm + k)));
    amax = vmaxvq_f32(mx);
#endif
    for (; k < K; k++) { float a = fabsf(xm[k]); if (a > amax) amax = a; }
    const float s = 127.0f / amax;
    int32_t sum = 0;
    k = 0;
#if defined(__AVX2__)
    const __m256 vs = _mm256_set1_ps(s), lo = _mm256_set1_ps(-128.f), hi = _mm256_set1_ps(127.f);
    __m256i vsum = _mm256_setzero_si256();
    for (; k + 8 <= K; k += 8) {
        __m256 r = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xm + k), vs), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i iv = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
        vsum = _mm256_add_epi32(vsum, iv);
        __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(iv), _mm256_extracti128_si256(iv, 1));
        _mm_storel_epi64((__m128i *)(qm + k), _mm_packs_epi16(p16, p16));
    }
    sum = hsum256(vsum);
#elif defined(T_NEON)
    const float32x4_t vs = vdupq_n_f32(s);
    int32x4_t vsum = vdupq_n_s32(0);
    for (; k + 8 <= K; k += 8) {
        /* vcvtnq: round to nearest, ties to even (= torch.round); saturating narrows clamp */
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xm + k), vs));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xm + k + 4), vs));
        int16x8_t p = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int8x8_t q8 = vqmovn_s16(p);
        vst1_s8(qm + k, q8);
        vsum = vaddq_s32(vsum, vpaddlq_s16(vmovl_s8(q8)));
    }
    sum = vaddvq_s32(vsum);
#endif
    for (; k < K; k++) {
        float r = nearbyintf(xm[k] * s); /* round-half-even, as torch.round */
        if (r > 127.f) r = 127.f; else if (r < -128.f) r = -128.f;
        qm[k] = (int8_t)r;
        sum += qm[k];
    }
    if (Kp > K) memset(qm + K, 0, Kp - K);
    *qsum = sum;
    *oscale = wscale / s;
}

/* y (M x N) = ternary_linear(rmsnorm(x) (M x K)).
 * norm_w: RMSNorm gain (K floats) or NULL to skip the norm; xs: >= M*K float scratch (per row,
 * so rows can be quantised in parallel); q: >= M*Kp int8 scratch; qsum/oscale: >= M each;
 * bias may be NULL; nthreads <= 1 runs single-threaded. */
#define PAR_MIN_WORK (1 << 19) /* weights x tokens below which threads cost more than they save */

static inline void store_out(float *y, int N, int m, int n, int32_t acc, const int32_t *qsum, const float *oscale,
                             float b) {
    y[(int64_t)m * N + n] = (float)(acc - qsum[m]) * oscale[m] + b;
}

void ternary_linear(const float *x, int M, int K, int Kp, const uint8_t *wp, int N, float wscale,
                    const float *bias, float *y, int8_t *q, const float *norm_w, float eps, float *xs,
                    int32_t *qsum, float *oscale, int nthreads) {
    const int nblk = Kp / BLK;
    const int64_t ldw = Kp / 4;
    const int par = nthreads > 1 && (int64_t)M * N * Kp >= PAR_MIN_WORK;
    (void)par;
    /* 1) normalise + quantise every token */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) if (par && M >= 2 * nthreads)
#endif
    for (int m = 0; m < M; m++)
        quantize_row(x + (int64_t)m * K, K, Kp, norm_w, eps, xs + (int64_t)m * K, q + (int64_t)m * Kp, wscale,
                     qsum + m, oscale + m);
    /* 2) ternary matmul over pairs of weight rows (2 rows x 4 tokens per tile), then the odd row */
    const int npairs = N / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) if (par)
#endif
    for (int p = 0; p < npairs; p++) {
        const int n = 2 * p;
        const uint8_t *w0 = wp + (int64_t)n * ldw, *w1 = w0 + ldw;
        const float b0 = bias ? bias[n] : 0.f, b1 = bias ? bias[n + 1] : 0.f;
        int m = 0;
#ifdef TILED
        for (; m + 4 <= M; m += 4) {
            int32_t o0[4], o1[4];
            dot_tile2x4(w0, w1, q + (int64_t)m * Kp, Kp, nblk, o0, o1);
            for (int i = 0; i < 4; i++) {
                store_out(y, N, m + i, n, o0[i], qsum, oscale, b0);
                store_out(y, N, m + i, n + 1, o1[i], qsum, oscale, b1);
            }
        }
#endif
        for (; m < M; m++) {
            int32_t o0, o1;
            dot_rows1(w0, q + (int64_t)m * Kp, Kp, nblk, &o0);
            dot_rows1(w1, q + (int64_t)m * Kp, Kp, nblk, &o1);
            store_out(y, N, m, n, o0, qsum, oscale, b0);
            store_out(y, N, m, n + 1, o1, qsum, oscale, b1);
        }
    }
    if (N & 1) {
        const int n = N - 1;
        const uint8_t *wn = wp + (int64_t)n * ldw;
        for (int m = 0; m < M; m++) {
            int32_t acc;
            dot_rows1(wn, q + (int64_t)m * Kp, Kp, nblk, &acc);
            store_out(y, N, m, n, acc, qsum, oscale, bias ? bias[n] : 0.f);
        }
    }
}

int ternary_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int ternary_block_size(void) { return BLK; }

int ternary_simd_level(void) {
#if defined(T_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return 4;
#elif defined(T_NEON)
    return 5;
#elif BLK == 256
    return 3;
#elif defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    return 2;
#elif defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}
