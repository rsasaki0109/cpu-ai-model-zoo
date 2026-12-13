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
 * Weight memory traffic is 2 bits/weight: 16x less than fp32.
 *
 * Built at import time with the system C compiler (-O3 -march=native); see __init__.py.
 */
#include <stdint.h>
#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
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
 * norm_w: RMSNorm gain (K floats) or NULL to skip the norm; xs: >= K float scratch;
 * q: >= M*Kp int8 scratch; qs: >= 2*M scratch (int32 sums, float scales); bias may be NULL. */
void ternary_linear(const float *x, int M, int K, int Kp, const uint8_t *wp, int N, float wscale,
                    const float *bias, float *y, int8_t *q, const float *norm_w, float eps, float *xs,
                    int32_t *qsum, float *oscale) {
    const int nblk = Kp / BLK;
    /* 1) normalise + quantise every token */
    for (int m = 0; m < M; m++)
        quantize_row(x + (int64_t)m * K, K, Kp, norm_w, eps, xs, q + (int64_t)m * Kp, wscale, qsum + m, oscale + m);
    /* 2) ternary matmul: 2 weight rows x 4 tokens per tile, then remainders */
    const int64_t ldw = Kp / 4;
    int n = 0;
#ifdef VEC
    for (; n + 2 <= N; n += 2) {
        const uint8_t *w0 = wp + (int64_t)n * ldw, *w1 = w0 + ldw;
        const float b0 = bias ? bias[n] : 0.f, b1 = bias ? bias[n + 1] : 0.f;
        int m = 0;
        for (; m + 4 <= M; m += 4) {
            int32_t o0[4], o1[4];
            dot_tile2x4(w0, w1, q + (int64_t)m * Kp, Kp, nblk, o0, o1);
            for (int i = 0; i < 4; i++) {
                float *ym = y + (int64_t)(m + i) * N + n;
                ym[0] = (float)(o0[i] - qsum[m + i]) * oscale[m + i] + b0;
                ym[1] = (float)(o1[i] - qsum[m + i]) * oscale[m + i] + b1;
            }
        }
        for (; m < M; m++) {
            int32_t o0, o1;
            dot_rows1(w0, q + (int64_t)m * Kp, Kp, nblk, &o0);
            dot_rows1(w1, q + (int64_t)m * Kp, Kp, nblk, &o1);
            y[(int64_t)m * N + n] = (float)(o0 - qsum[m]) * oscale[m] + b0;
            y[(int64_t)m * N + n + 1] = (float)(o1 - qsum[m]) * oscale[m] + b1;
        }
    }
#endif
    for (; n < N; n++) {
        const uint8_t *wn = wp + (int64_t)n * ldw;
        const float bn = bias ? bias[n] : 0.f;
        for (int m = 0; m < M; m++) {
            int32_t acc;
            dot_rows1(wn, q + (int64_t)m * Kp, Kp, nblk, &acc);
            y[(int64_t)m * N + n] = (float)(acc - qsum[m]) * oscale[m] + bn;
        }
    }
}

int ternary_block_size(void) { return BLK; }

int ternary_simd_level(void) {
#if BLK == 256
    return 3;
#elif defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__))
    return 2;
#elif defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}
