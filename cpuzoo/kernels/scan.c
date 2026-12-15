/* Fused recurrent kernels for CPUs, forward and backward: the selective scan of Mamba-1
 * (`mamba`), the generalised delta rule of RWKV-7 (`rwkv7`), the diagonal linear scan of
 * minGRU (`mingru`) and scalar-decay retention (`retnet`, `gated_retnet`), in that order.
 *
 * Selective scan:
 *
 *   h_t[e,n] = exp(max(dt_t[e] A[e,n], LA_MIN)) h_{t-1}[e,n] + dt_t[e] u_t[e] B_t[n]
 *   y_t[e]   = sum_n C_t[n] h_t[e,n]                         (h_0 = 0; D*u is added by the caller)
 *
 * u, dt, y: (B, T, E); Bm, Cm: (B, T, N); At = A transposed: (N, E), A < 0.
 *
 * Why a kernel: in PyTorch the E*N recurrences need (B, T, E, N) tensors for the decay, the
 * input and the state -- memory traffic, not arithmetic, dominates a training step on a CPU.
 * Here the state of a block of EB channels lives in registers / L1 while the scan walks over
 * time, and the inner loops run over contiguous channels so they vectorise (exp included,
 * via a Cephes-style polynomial). Work is split over (batch, channel block) with OpenMP.
 *
 * The backward pass recomputes the states of its block (T*N*EB floats, in L2) instead of
 * storing them, then runs the adjoint recurrence g_t = C_t gy_t + a_{t+1} g_{t+1} in reverse.
 * Reductions over channels (dB, dC) and over the batch (dA) are written to per-task partial
 * buffers and summed by the caller, so no atomics are needed.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EB 32
#define NMAX 16
#define LA_MIN (-10.0f)

/* Sums over channels are accumulated in per-lane arrays and reduced afterwards (hsum) instead of
 * with `omp simd reduction`: GCC 13 miscompiles such reductions for SVE (-mcpu=neoverse-v2)
 * inside an OpenMP parallel region (wrong dB/dC; reproduced under qemu). */
static inline float hsum(const float *x, int n) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int i = 0;
    for (; i + 8 <= n; i += 8)  /* 8 independent lanes: vectorises without reassociation flags */
        for (int l = 0; l < 8; l++) acc[l] += x[i + l];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; i++) s += x[i];
    return s;
}

#if defined(_OPENMP)
#define SIMD _Pragma("omp simd")
#else
#define SIMD
#endif

/* exp(x) for x in [-88, 0]; relative error ~2e-7 (Cephes expf). Branch-free so it vectorises. */
static inline float fexp(float x) {
    float fn = (float)(int)(x * 1.44269504088896341f - 0.5f); /* round-to-nearest for x <= 0 */
    float r = x - fn * 0.693359375f + fn * 2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    int32_t bits = ((int32_t)fn + 127) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof scale);
    return p * scale;
}

/* max(x, LA_MIN) written so that GCC still vectorises the loop around it (fmaxf / ?: do not,
 * presumably because of NaN semantics); absolute error <= ulp(10) ~ 1e-6 in the log-decay. */
static inline float clamp_la(float x) { return 0.5f * (x + LA_MIN + fabsf(x - LA_MIN)); }

int scan_max_state(void) { return NMAX; }

int scan_has_openmp(void) {
#if defined(_OPENMP)
    return 1;
#else
    return 0;
#endif
}

float scan_exp(float x) { return fexp(x); } /* exposed for tests */

/* Copy n floats into a zero-padded block of EB (tail blocks: dt = 0 gives a = 1, x = 0). */
static inline void load_block(float *dst, const float *src, int n) {
    memcpy(dst, src, n * sizeof(float));
    for (int e = n; e < EB; e++) dst[e] = 0.0f;
}

/* One time step of the forward recurrence on a block; all loops have constant trip count EB. */
static inline void step_block(float h[NMAX][EB], const float Ab[NMAX][EB], const float *dtl, const float *ul,
                              const float *Bt, const float *Ct, int N, float *yt, float *Ht) {
    float dx[EB];
    SIMD for (int e = 0; e < EB; e++) { dx[e] = dtl[e] * ul[e]; if (yt) yt[e] = 0.0f; }
    for (int n = 0; n < N; n++) {
        const float bn = Bt[n], cn = Ct ? Ct[n] : 0.0f;
        float *hn = h[n];
        const float *An = Ab[n];
        SIMD for (int e = 0; e < EB; e++) {
            const float a = fexp(clamp_la(dtl[e] * An[e]));
            hn[e] = a * hn[e] + dx[e] * bn;
        }
        if (yt) SIMD for (int e = 0; e < EB; e++) yt[e] += cn * hn[e];
        if (Ht) memcpy(Ht + (size_t)n * EB, hn, sizeof(float) * EB);
    }
}

static inline void load_A(float Ab[NMAX][EB], const float *At, int N, int E, int e0, int ne) {
    for (int n = 0; n < N; n++) load_block(Ab[n], At + (size_t)n * E + e0, ne);
}

void selective_scan_fwd(const float *u, const float *dt, const float *At, const float *Bm, const float *Cm,
                        float *y, int B, int T, int E, int N) {
    const int nb = (E + EB - 1) / EB;
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int blk = 0; blk < nb; blk++) {
            const int e0 = blk * EB, ne = E - e0 < EB ? E - e0 : EB;
            float h[NMAX][EB], Ab[NMAX][EB];
            memset(h, 0, sizeof h);
            load_A(Ab, At, N, E, e0, ne);
            for (int t = 0; t < T; t++) {
                const size_t o = ((size_t)b * T + t) * E + e0;
                float dtl[EB], ul[EB], yt[EB];
                load_block(dtl, dt + o, ne);
                load_block(ul, u + o, ne);
                step_block(h, (const float (*)[EB])Ab, dtl, ul, Bm + ((size_t)b * T + t) * N,
                           Cm + ((size_t)b * T + t) * N, N, yt, NULL);
                memcpy(y + o, yt, ne * sizeof(float));
            }
        }
    }
}

/* gy: (B, T, E). Outputs: du, ddt (B, T, E); dA_part (B, N, E); dB_part, dC_part (B, nb, T, N)
 * where nb = ceil(E / EB) (see scan_block). Returns 0, or -1 if scratch allocation failed. */
int selective_scan_bwd(const float *u, const float *dt, const float *At, const float *Bm, const float *Cm,
                       const float *gy, float *du, float *ddt, float *dA_part, float *dB_part, float *dC_part,
                       int B, int T, int E, int N) {
    const int nb = (E + EB - 1) / EB;
    int fail = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(|:fail)
    for (int b = 0; b < B; b++) {
        for (int blk = 0; blk < nb; blk++) {
            const int e0 = blk * EB, ne = E - e0 < EB ? E - e0 : EB;
            float *H = (float *)malloc((size_t)(T + 1) * N * EB * sizeof(float));
            if (!H) { fail = 1; continue; }
            float h[NMAX][EB], Ab[NMAX][EB];
            memset(h, 0, sizeof h);
            memset(H, 0, (size_t)N * EB * sizeof(float));  /* H[0] = h_0 = 0; H[t+1] = h_t */
            load_A(Ab, At, N, E, e0, ne);
            for (int t = 0; t < T; t++) {  /* recompute the states of this block */
                const size_t o = ((size_t)b * T + t) * E + e0;
                float dtl[EB], ul[EB];
                load_block(dtl, dt + o, ne);
                load_block(ul, u + o, ne);
                step_block(h, (const float (*)[EB])Ab, dtl, ul, Bm + ((size_t)b * T + t) * N, NULL, N, NULL,
                           H + (size_t)(t + 1) * N * EB);
            }
            /* adjoint recurrence g_t = C_t gy_t + a_{t+1} g_{t+1}, reverse time */
            float g[NMAX][EB], dAl[NMAX][EB];
            memset(g, 0, sizeof g);
            memset(dAl, 0, sizeof dAl);
            float *dBp = dB_part + ((size_t)b * nb + blk) * T * N;
            float *dCp = dC_part + ((size_t)b * nb + blk) * T * N;
            for (int t = T - 1; t >= 0; t--) {
                const size_t o = ((size_t)b * T + t) * E + e0;
                const float *Bt = Bm + ((size_t)b * T + t) * N, *Ct = Cm + ((size_t)b * T + t) * N;
                float dtl[EB], ul[EB], gyl[EB], dx[EB], dd[EB];
                load_block(dtl, dt + o, ne);
                load_block(ul, u + o, ne);
                load_block(gyl, gy + o, ne);
                SIMD for (int e = 0; e < EB; e++) { dx[e] = 0.0f; dd[e] = 0.0f; }
                for (int n = 0; n < N; n++) {
                    const float bn = Bt[n], cn = Ct[n];
                    const float *An = Ab[n];
                    const float *Ht = H + ((size_t)(t + 1) * N + n) * EB, *Hp = H + ((size_t)t * N + n) * EB;
                    float *gn = g[n], *dAn = dAl[n];
                    float sb[EB], sc[EB];
                    SIMD for (int e = 0; e < EB; e++) {
                        const float gg = gn[e] + gyl[e] * cn;  /* dL/dh_t */
                        sc[e] = gyl[e] * Ht[e];
                        sb[e] = gg * dtl[e] * ul[e];
                        dx[e] += gg * bn;
                        const float la = dtl[e] * An[e];
                        const float keep = (float)(la >= LA_MIN);
                        const float a = fexp(clamp_la(la));
                        const float dla = keep * gg * Hp[e] * a;
                        dd[e] += dla * An[e];
                        dAn[e] += dla * dtl[e];
                        gn[e] = a * gg;                      /* carried to h_{t-1} */
                    }
                    dBp[(size_t)t * N + n] = hsum(sb, EB);
                    dCp[(size_t)t * N + n] = hsum(sc, EB);
                }
                for (int e = 0; e < ne; e++) {
                    du[o + e] = dx[e] * dtl[e];
                    ddt[o + e] = dd[e] + dx[e] * ul[e];
                }
            }
            for (int n = 0; n < N; n++)
                memcpy(dA_part + ((size_t)b * N + n) * E + e0, dAl[n], ne * sizeof(float));
            free(H);
        }
    }
    return fail ? -1 : 0;
}

int scan_block(void) { return EB; }

/* ------------------------------------------------------------------------------------------
 * Generalised delta rule (RWKV-7 time mixing), per batch b and head h with a matrix state:
 *
 *   S_t = S_{t-1} (diag(w_t) + alpha_t^T beta_t) + v_t^T k_t,      y_t = S_t r_t
 *
 * r, w, k, v, alpha, beta, y: (B, T, H, S). Row i of S evolves on its own,
 *   s_i <- s_i * w + (s_i . alpha) beta + v_i k,
 * so the state is stored transposed (St[j*S + i] = S[i, j]) and every inner loop runs over
 * rows i: no horizontal reductions in the forward pass. Work is split over (b, h).
 * The backward pass recomputes and keeps the T states of its head (T*S*S floats) and runs the
 * adjoint G_{t-1} = G_t diag(w_t) + (G_t beta_t^T) alpha_t, with G_t += gy_t^T r_t.
 * ---------------------------------------------------------------------------------------- */
#define SMAX 64

int delta_max_head(void) { return SMAX; }

static inline void delta_step(float *St, const float *w, const float *k, const float *v, const float *al,
                              const float *be, int S) {
    float p[SMAX];
    SIMD for (int i = 0; i < S; i++) p[i] = 0.0f;
    for (int j = 0; j < S; j++) {
        const float aj = al[j], *Sj = St + (size_t)j * S;
        SIMD for (int i = 0; i < S; i++) p[i] += Sj[i] * aj;
    }
    for (int j = 0; j < S; j++) {
        const float wj = w[j], bj = be[j], kj = k[j];
        float *Sj = St + (size_t)j * S;
        SIMD for (int i = 0; i < S; i++) Sj[i] = Sj[i] * wj + p[i] * bj + v[i] * kj;
    }
}

void delta_rule_fwd(const float *r, const float *w, const float *k, const float *v, const float *al,
                    const float *be, float *y, int B, int T, int H, int S) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            float St[SMAX * SMAX];
            memset(St, 0, sizeof(float) * S * S);
            for (int t = 0; t < T; t++) {
                const size_t o = (((size_t)b * T + t) * H + h) * S;
                delta_step(St, w + o, k + o, v + o, al + o, be + o, S);
                float yt[SMAX];
                SIMD for (int i = 0; i < S; i++) yt[i] = 0.0f;
                for (int j = 0; j < S; j++) {
                    const float rj = r[o + j], *Sj = St + (size_t)j * S;
                    SIMD for (int i = 0; i < S; i++) yt[i] += Sj[i] * rj;
                }
                memcpy(y + o, yt, sizeof(float) * S);
            }
        }
    }
}

/* All gradient outputs have the input layout (B, T, H, S). Returns 0, or -1 on allocation failure. */
int delta_rule_bwd(const float *r, const float *w, const float *k, const float *v, const float *al,
                   const float *be, const float *gy, float *dr, float *dw, float *dk, float *dv, float *dal,
                   float *dbe, int B, int T, int H, int S) {
    int fail = 0;
    const size_t SS = (size_t)S * S;
#pragma omp parallel for collapse(2) schedule(static) reduction(|:fail)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            float *Hs = (float *)malloc((T + 1) * SS * sizeof(float));  /* Hs[t+1] = S_t, Hs[0] = 0 */
            if (!Hs) { fail = 1; continue; }
            memset(Hs, 0, SS * sizeof(float));
            for (int t = 0; t < T; t++) {
                const size_t o = (((size_t)b * T + t) * H + h) * S;
                memcpy(Hs + (t + 1) * SS, Hs + t * SS, SS * sizeof(float));
                delta_step(Hs + (t + 1) * SS, w + o, k + o, v + o, al + o, be + o, S);
            }
            float G[SMAX * SMAX];
            memset(G, 0, sizeof(float) * SS);
            for (int t = T - 1; t >= 0; t--) {
                const size_t o = (((size_t)b * T + t) * H + h) * S;
                const float *Sc = Hs + (t + 1) * SS, *Sp = Hs + t * SS;
                const float *gyt = gy + o, *vt = v + o;
                float p[SMAX], dp[SMAX], dvv[SMAX];
                SIMD for (int i = 0; i < S; i++) { p[i] = 0.0f; dp[i] = 0.0f; dvv[i] = 0.0f; }
                for (int j = 0; j < S; j++) {
                    const float aj = al[o + j], *Spj = Sp + (size_t)j * S;
                    SIMD for (int i = 0; i < S; i++) p[i] += Spj[i] * aj;
                }
                for (int j = 0; j < S; j++) {
                    const float rj = r[o + j], kj = k[o + j], bj = be[o + j];
                    const float *Scj = Sc + (size_t)j * S, *Spj = Sp + (size_t)j * S;
                    float *Gj = G + (size_t)j * S;
                    float drj[SMAX], dkj[SMAX], dwj[SMAX], dbj[SMAX];
                    SIMD for (int i = 0; i < S; i++) {
                        const float gg = Gj[i] + gyt[i] * rj;   /* dL/dS_t[i, j] */
                        Gj[i] = gg;
                        drj[i] = gyt[i] * Scj[i];
                        dvv[i] += gg * kj;
                        dkj[i] = vt[i] * gg;
                        dwj[i] = gg * Spj[i];
                        dbj[i] = p[i] * gg;
                        dp[i] += gg * bj;
                    }
                    dr[o + j] = hsum(drj, S);
                    dk[o + j] = hsum(dkj, S);
                    dw[o + j] = hsum(dwj, S);
                    dbe[o + j] = hsum(dbj, S);
                }
                for (int j = 0; j < S; j++) {
                    const float wj = w[o + j], aj = al[o + j], *Spj = Sp + (size_t)j * S;
                    float *Gj = G + (size_t)j * S;
                    float daj[SMAX];
                    SIMD for (int i = 0; i < S; i++) {
                        daj[i] = dp[i] * Spj[i];
                        Gj[i] = Gj[i] * wj + dp[i] * aj;       /* carried to S_{t-1} */
                    }
                    dal[o + j] = hsum(daj, S);
                }
                memcpy(dv + o, dvv, sizeof(float) * S);
            }
            free(Hs);
        }
    }
    return fail ? -1 : 0;
}

/* ------------------------------------------------------------------ linear scan (minGRU)
 *
 *   h_t[d] = exp(la_t[d]) h_{t-1}[d] + b_t[d]        (h_0 = 0; la, b, h: (B, T, D), la <= 0)
 *
 * The caller clamps la to >= LA_MIN; the kernel clamps again only to keep fexp in range.
 * Work is split over (batch, block of LB channels); the inner loops run over contiguous
 * channels of a zero-padded local block so they vectorise. The backward pass reads the saved
 * outputs h and runs the adjoint g_t = gh_t + a_{t+1} g_{t+1}:  db_t = g_t,
 * dla_t = g_t a_t h_{t-1}.
 */
#define LB 64

void linear_scan_fwd(const float *la, const float *bx, float *h, int B, int T, int D) {
    const int nb = (D + LB - 1) / LB;
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int blk = 0; blk < nb; blk++) {
            const int d0 = blk * LB, n = D - d0 < LB ? D - d0 : LB;
            float hs[LB], lt[LB], bt[LB];
            for (int i = 0; i < LB; i++) { hs[i] = 0.0f; lt[i] = 0.0f; bt[i] = 0.0f; }
            for (int t = 0; t < T; t++) {
                const size_t o = ((size_t)b * T + t) * D + d0;
                memcpy(lt, la + o, sizeof(float) * n);
                memcpy(bt, bx + o, sizeof(float) * n);
                SIMD for (int i = 0; i < LB; i++) hs[i] = fexp(clamp_la(lt[i])) * hs[i] + bt[i];
                memcpy(h + o, hs, sizeof(float) * n);
            }
        }
    }
}

void linear_scan_bwd(const float *la, const float *h, const float *gh, float *dla, float *db,
                     int B, int T, int D) {
    const int nb = (D + LB - 1) / LB;
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int blk = 0; blk < nb; blk++) {
            const int d0 = blk * LB, n = D - d0 < LB ? D - d0 : LB;
            float c[LB], lt[LB], gt[LB], hp[LB], g[LB], a[LB];
            for (int i = 0; i < LB; i++) { c[i] = 0.0f; lt[i] = 0.0f; gt[i] = 0.0f; hp[i] = 0.0f; }
            for (int t = T - 1; t >= 0; t--) {
                const size_t o = ((size_t)b * T + t) * D + d0;
                memcpy(lt, la + o, sizeof(float) * n);
                memcpy(gt, gh + o, sizeof(float) * n);
                if (t > 0) memcpy(hp, h + o - D, sizeof(float) * n);
                else for (int i = 0; i < LB; i++) hp[i] = 0.0f;
                SIMD for (int i = 0; i < LB; i++) {
                    a[i] = fexp(clamp_la(lt[i]));
                    g[i] = gt[i] + c[i];
                    c[i] = a[i] * g[i];
                    hp[i] = c[i] * hp[i];          /* dla = g a h_{t-1} */
                }
                memcpy(db + o, g, sizeof(float) * n);
                memcpy(dla + o, hp, sizeof(float) * n);
            }
        }
    }
}

/* ------------------------------------------------------------------ gated retention
 *
 *   S_t = a_t S_{t-1} + v_t^T k_t,   y_t = S_t q_t,   a_t = exp(la_t)   (one decay per head)
 *
 * q, k, v, y: (B, T, H, S); la: (B, T, H). This is the recurrent form of (gated) retention /
 * Mamba-2's SSD with a scalar decay; the state is stored transposed (St[j*S + i] = S[i, j]) as
 * in the delta rule below. The backward pass checkpoints the state every RCK steps and
 * recomputes the states of one chunk at a time (RCK*S*S floats, in L2), then runs the adjoint
 * G_t = q_t gy_t^T + a_{t+1} G_{t+1}.
 */
#define RCK 16

static inline void ret_step(float *St, float a, const float *k, const float *v, int S) {
    for (int j = 0; j < S; j++) {
        const float kj = k[j];
        float *Sj = St + (size_t)j * S;
        SIMD for (int i = 0; i < S; i++) Sj[i] = a * Sj[i] + v[i] * kj;
    }
}

void retention_fwd(const float *q, const float *k, const float *v, const float *la, float *y,
                   int B, int T, int H, int S) {
#pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            float St[SMAX * SMAX];
            memset(St, 0, sizeof(float) * S * S);
            for (int t = 0; t < T; t++) {
                const size_t o = (((size_t)b * T + t) * H + h) * S;
                ret_step(St, expf(la[((size_t)b * T + t) * H + h]), k + o, v + o, S);
                float yt[SMAX];
                SIMD for (int i = 0; i < S; i++) yt[i] = 0.0f;
                for (int j = 0; j < S; j++) {
                    const float qj = q[o + j], *Sj = St + (size_t)j * S;
                    SIMD for (int i = 0; i < S; i++) yt[i] += Sj[i] * qj;
                }
                memcpy(y + o, yt, sizeof(float) * S);
            }
        }
    }
}

/* Returns 0, or -1 on allocation failure. Gradients have the layout of their inputs. */
int retention_bwd(const float *q, const float *k, const float *v, const float *la, const float *gy,
                  float *dq, float *dk, float *dv, float *dla, int B, int T, int H, int S) {
    int fail = 0;
    const size_t SS = (size_t)S * S;
    const int nck = (T + RCK - 1) / RCK;
#pragma omp parallel for collapse(2) schedule(static) reduction(|:fail)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            /* ck[c] = state entering chunk c; buf[s] = state after step c*RCK + s - 1 (buf[0] = ck[c]) */
            float *ck = (float *)malloc(((size_t)nck + RCK + 1) * SS * sizeof(float));
            if (!ck) { fail = 1; continue; }
            float *buf = ck + (size_t)nck * SS;
            float St[SMAX * SMAX], G[SMAX * SMAX];
            memset(St, 0, sizeof(float) * SS);
            for (int t = 0; t < T; t++) {
                if (t % RCK == 0) memcpy(ck + (size_t)(t / RCK) * SS, St, SS * sizeof(float));
                const size_t o = (((size_t)b * T + t) * H + h) * S;
                ret_step(St, expf(la[((size_t)b * T + t) * H + h]), k + o, v + o, S);
            }
            memset(G, 0, sizeof(float) * SS);
            for (int c = nck - 1; c >= 0; c--) {
                const int t0 = c * RCK, t1 = t0 + RCK < T ? t0 + RCK : T;
                memcpy(buf, ck + (size_t)c * SS, SS * sizeof(float));
                for (int t = t0; t < t1; t++) {
                    const size_t o = (((size_t)b * T + t) * H + h) * S;
                    float *nx = buf + (size_t)(t - t0 + 1) * SS;
                    memcpy(nx, nx - SS, SS * sizeof(float));
                    ret_step(nx, expf(la[((size_t)b * T + t) * H + h]), k + o, v + o, S);
                }
                for (int t = t1 - 1; t >= t0; t--) {
                    const size_t o = (((size_t)b * T + t) * H + h) * S;
                    const size_t oa = ((size_t)b * T + t) * H + h;
                    const float a = expf(la[oa]);
                    const float *Sc = buf + (size_t)(t - t0 + 1) * SS, *Sp = Sc - SS;
                    const float *gyt = gy + o, *vt = v + o;
                    float dvv[SMAX], dacc[SMAX];
                    SIMD for (int i = 0; i < S; i++) { dvv[i] = 0.0f; dacc[i] = 0.0f; }
                    for (int j = 0; j < S; j++) {
                        const float qj = q[o + j], kj = k[o + j];
                        const float *Scj = Sc + (size_t)j * S, *Spj = Sp + (size_t)j * S;
                        float *Gj = G + (size_t)j * S;
                        float dqj[SMAX], dkj[SMAX];
                        SIMD for (int i = 0; i < S; i++) {
                            const float gg = Gj[i] + gyt[i] * qj;   /* dL/dS_t[i, j] */
                            dqj[i] = gyt[i] * Scj[i];
                            dkj[i] = vt[i] * gg;
                            dvv[i] += gg * kj;
                            dacc[i] += gg * Spj[i];
                            Gj[i] = gg * a;                          /* carried to S_{t-1} */
                        }
                        dq[o + j] = hsum(dqj, S);
                        dk[o + j] = hsum(dkj, S);
                    }
                    memcpy(dv + o, dvv, sizeof(float) * S);
                    dla[oa] = hsum(dacc, S) * a;
                }
            }
            free(ck);
        }
    }
    return fail ? -1 : 0;
}
