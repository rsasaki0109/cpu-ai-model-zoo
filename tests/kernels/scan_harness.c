/* Standalone check of scan.c (selective scan, delta rule, linear scan, retention; forward and backward) against
 * double-precision references: forward outputs directly, gradients by central differences along
 * a random direction. Used by tests/test_components.py to test ARM builds (NEON, SVE) on x86
 * via a cross-compiler + qemu. Prints one line per check; "FAIL" marks a failure. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void selective_scan_fwd(const float *, const float *, const float *, const float *, const float *, float *, int,
                        int, int, int);
int selective_scan_bwd(const float *, const float *, const float *, const float *, const float *, const float *,
                       float *, float *, float *, float *, float *, int, int, int, int);
void delta_rule_fwd(const float *, const float *, const float *, const float *, const float *, const float *,
                    float *, int, int, int, int);
int delta_rule_bwd(const float *, const float *, const float *, const float *, const float *, const float *,
                   const float *, float *, float *, float *, float *, float *, float *, int, int, int, int);
int scan_block(void);
void linear_scan_fwd(const float *, const float *, float *, int, int, int);
void linear_scan_bwd(const float *, const float *, const float *, float *, float *, int, int, int);
void retention_fwd(const float *, const float *, const float *, const float *, float *, int, int, int, int);
int retention_bwd(const float *, const float *, const float *, const float *, const float *, float *, float *,
                  float *, float *, int, int, int, int);

static float r01(void) { return rand() / (float)RAND_MAX; }
static int fails = 0;

static void report(const char *what, double got, double want, double tol) {
    double err = want == 0 ? fabs(got) : fabs(got - want) / fabs(want);
    int bad = !(err < tol);
    fails += bad;
    printf("%s %s got %.7g want %.7g rel %.2e\n", bad ? "FAIL" : "ok  ", what, got, want, err);
}

/* ---- selective scan: L = sum gy * y, y from a double-precision recurrence ---- */
enum { B = 2, T = 9, E = 37, N = 3 };
static float u[B * T * E], dt[B * T * E], At[N * E], Bm[B * T * N], Cm[B * T * N], gy[B * T * E];

static double ssm_ref(double *yout) {
    double L = 0;
    for (int b = 0; b < B; b++)
        for (int e = 0; e < E; e++) {
            double h[N] = {0};
            for (int t = 0; t < T; t++) {
                int o = (b * T + t) * E + e;
                double y = 0;
                for (int n = 0; n < N; n++) {
                    double la = (double)dt[o] * At[n * E + e];
                    if (la < -10) la = -10;
                    h[n] = exp(la) * h[n] + (double)dt[o] * u[o] * Bm[(b * T + t) * N + n];
                    y += Cm[(b * T + t) * N + n] * h[n];
                }
                if (yout) yout[o] = y;
                L += y * gy[o];
            }
        }
    return L;
}

static void check_ssm(void) {
    for (int i = 0; i < B * T * E; i++) { u[i] = r01() - 0.5f; dt[i] = 3 * r01(); gy[i] = r01() - 0.5f; }
    for (int i = 0; i < N * E; i++) At[i] = -8 * r01() - 0.1f;  /* dt*A < -10 occurs: clamp path */
    for (int i = 0; i < B * T * N; i++) { Bm[i] = r01() - 0.5f; Cm[i] = r01() - 0.5f; }
    static float y[B * T * E];
    static double yr[B * T * E];
    selective_scan_fwd(u, dt, At, Bm, Cm, y, B, T, E, N);
    ssm_ref(yr);
    double err = 0, mx = 0;
    for (int i = 0; i < B * T * E; i++) { err = fmax(err, fabs(y[i] - yr[i])); mx = fmax(mx, fabs(yr[i])); }
    report("ssm fwd (max abs err / max)", err / mx, 0, 1e-5);
    int nb = (E + scan_block() - 1) / scan_block();
    float *du = calloc(B * T * E, 4), *ddt = calloc(B * T * E, 4), *dA = calloc(B * N * E, 4);
    float *dB = calloc(B * nb * T * N, 4), *dC = calloc(B * nb * T * N, 4);
    if (selective_scan_bwd(u, dt, At, Bm, Cm, gy, du, ddt, dA, dB, dC, B, T, E, N)) report("ssm bwd rc", 1, 0, 0);
    float *xs[5] = {u, dt, At, Bm, Cm};
    int ns[5] = {B * T * E, B * T * E, N * E, B * T * N, B * T * N};
    const char *nm[5] = {"ssm d/du", "ssm d/ddt", "ssm d/dA", "ssm d/dB", "ssm d/dC"};
    for (int k = 0; k < 5; k++) {
        int n = ns[k];
        float *d = malloc(n * 4), *x0 = malloc(n * 4);
        memcpy(x0, xs[k], n * 4);
        double an = 0;
        for (int i = 0; i < n; i++) {
            d[i] = r01() - 0.5f;
            double g = 0;
            if (k == 0) g = du[i];
            else if (k == 1) g = ddt[i];
            else if (k == 2) { for (int b = 0; b < B; b++) g += dA[(b * N + i / E) * E + i % E]; }
            else { for (int j = 0; j < nb; j++) g += (k == 3 ? dB : dC)[((i / (T * N)) * nb + j) * T * N + i % (T * N)]; }
            an += g * d[i];
        }
        double eps = 1e-2;
        for (int i = 0; i < n; i++) xs[k][i] = x0[i] + eps * d[i];
        double Lp = ssm_ref(NULL);
        for (int i = 0; i < n; i++) xs[k][i] = x0[i] - eps * d[i];
        double Lm = ssm_ref(NULL);
        memcpy(xs[k], x0, n * 4);
        report(nm[k], an, (Lp - Lm) / (2 * eps), 2e-3);
        free(d); free(x0);
    }
    free(du); free(ddt); free(dA); free(dB); free(dC);
}

/* ---- delta rule: S_t = S_{t-1}(diag w + al^T be) + v^T k, y = S r; per (b, h) ---- */
enum { DB = 2, DT = 11, DH = 2, DS = 19, DD = DH * DS };
static float r_[DB * DT * DD], w_[DB * DT * DD], k_[DB * DT * DD], v_[DB * DT * DD], al_[DB * DT * DD],
    be_[DB * DT * DD], gyd[DB * DT * DD];

static double delta_ref(double *yout) {
    double L = 0;
    for (int b = 0; b < DB; b++)
        for (int h = 0; h < DH; h++) {
            double S[DS][DS] = {{0}};
            for (int t = 0; t < DT; t++) {
                int o = ((b * DT + t) * DH + h) * DS;
                for (int i = 0; i < DS; i++) {
                    double p = 0;
                    for (int j = 0; j < DS; j++) p += S[i][j] * al_[o + j];
                    for (int j = 0; j < DS; j++) S[i][j] = S[i][j] * w_[o + j] + p * be_[o + j] + (double)v_[o + i] * k_[o + j];
                    double y = 0;
                    for (int j = 0; j < DS; j++) y += S[i][j] * r_[o + j];
                    if (yout) yout[o + i] = y;
                    L += y * gyd[o + i];
                }
            }
        }
    return L;
}

static void check_delta(void) {
    int n = DB * DT * DD;
    for (int i = 0; i < n; i++) {
        r_[i] = r01() - 0.5f; k_[i] = r01() - 0.5f; v_[i] = r01() - 0.5f; w_[i] = 0.55f + 0.45f * r01();
        gyd[i] = r01() - 0.5f;
    }
    for (int i = 0; i < n; i += DS) {  /* al = -kk, be = a * kk with kk unit-norm per head */
        double nrm = 0;
        float kk[DS];
        for (int j = 0; j < DS; j++) { kk[j] = r01() - 0.5f; nrm += kk[j] * kk[j]; }
        for (int j = 0; j < DS; j++) { kk[j] /= sqrt(nrm); al_[i + j] = -kk[j]; be_[i + j] = r01() * kk[j]; }
    }
    static float y[DB * DT * DD];
    static double yr[DB * DT * DD];
    delta_rule_fwd(r_, w_, k_, v_, al_, be_, y, DB, DT, DH, DS);
    delta_ref(yr);
    double err = 0, mx = 0;
    for (int i = 0; i < n; i++) { err = fmax(err, fabs(y[i] - yr[i])); mx = fmax(mx, fabs(yr[i])); }
    report("delta fwd (max abs err / max)", err / mx, 0, 1e-5);
    float *g[6];
    for (int q = 0; q < 6; q++) g[q] = calloc(n, 4);
    if (delta_rule_bwd(r_, w_, k_, v_, al_, be_, gyd, g[0], g[1], g[2], g[3], g[4], g[5], DB, DT, DH, DS))
        report("delta bwd rc", 1, 0, 0);
    float *xs[6] = {r_, w_, k_, v_, al_, be_};
    const char *nm[6] = {"delta d/dr", "delta d/dw", "delta d/dk", "delta d/dv", "delta d/dalpha", "delta d/dbeta"};
    float *d = malloc(n * 4), *x0 = malloc(n * 4);
    for (int q = 0; q < 6; q++) {
        memcpy(x0, xs[q], n * 4);
        double an = 0;
        for (int i = 0; i < n; i++) { d[i] = r01() - 0.5f; an += (double)g[q][i] * d[i]; }
        double eps = 1e-2;
        for (int i = 0; i < n; i++) xs[q][i] = x0[i] + eps * d[i];
        double Lp = delta_ref(NULL);
        for (int i = 0; i < n; i++) xs[q][i] = x0[i] - eps * d[i];
        double Lm = delta_ref(NULL);
        memcpy(xs[q], x0, n * 4);
        report(nm[q], an, (Lp - Lm) / (2 * eps), 2e-3);
        free(g[q]);
    }
    free(d); free(x0);
}

/* Directional derivative of ref() along a random d by central differences, vs <grad, d>. */
static void fd_check(const char *name, float *x, const float *grad, int n, double (*ref)(double *)) {
    float *d = malloc(n * 4), *x0 = malloc(n * 4);
    memcpy(x0, x, n * 4);
    double an = 0, eps = 1e-2;
    for (int i = 0; i < n; i++) { d[i] = r01() - 0.5f; an += (double)grad[i] * d[i]; }
    for (int i = 0; i < n; i++) x[i] = x0[i] + eps * d[i];
    double Lp = ref(NULL);
    for (int i = 0; i < n; i++) x[i] = x0[i] - eps * d[i];
    double Lm = ref(NULL);
    memcpy(x, x0, n * 4);
    report(name, an, (Lp - Lm) / (2 * eps), 2e-3);
    free(d); free(x0);
}

static void fwd_check(const char *name, const float *y, const double *yr, int n) {
    double err = 0, mx = 0;
    for (int i = 0; i < n; i++) { err = fmax(err, fabs(y[i] - yr[i])); mx = fmax(mx, fabs(yr[i])); }
    report(name, err / mx, 0, 1e-5);
}

/* ---- linear scan: h_t = exp(la_t) h_{t-1} + b_t (D not a multiple of the block) ---- */
enum { LB_ = 2, LT = 13, LD = 70 };
static float lla[LB_ * LT * LD], lbx[LB_ * LT * LD], lgh[LB_ * LT * LD];

static double lin_ref(double *yout) {
    double L = 0;
    for (int b = 0; b < LB_; b++)
        for (int d = 0; d < LD; d++) {
            double h = 0;
            for (int t = 0; t < LT; t++) {
                int o = (b * LT + t) * LD + d;
                h = exp(lla[o]) * h + lbx[o];
                if (yout) yout[o] = h;
                L += h * lgh[o];
            }
        }
    return L;
}

static void check_linear(void) {
    int n = LB_ * LT * LD;
    for (int i = 0; i < n; i++) { lla[i] = -4 * r01(); lbx[i] = r01() - 0.5f; lgh[i] = r01() - 0.5f; }
    static float h[LB_ * LT * LD], dla[LB_ * LT * LD], db[LB_ * LT * LD];
    static double hr[LB_ * LT * LD];
    linear_scan_fwd(lla, lbx, h, LB_, LT, LD);
    lin_ref(hr);
    fwd_check("linear fwd (max abs err / max)", h, hr, n);
    linear_scan_bwd(lla, h, lgh, dla, db, LB_, LT, LD);
    fd_check("linear d/dla", lla, dla, n, lin_ref);
    fd_check("linear d/db", lbx, db, n, lin_ref);
}

/* ---- retention: S_t = a_t S_{t-1} + v^T k, y = S q (T spans several checkpoint chunks) ---- */
enum { RB = 2, RT = 37, RH = 2, RS = 19, RD = RH * RS };
static float rq[RB * RT * RD], rk[RB * RT * RD], rv[RB * RT * RD], rla[RB * RT * RH], rgy[RB * RT * RD];

static double ret_ref(double *yout) {
    double L = 0;
    for (int b = 0; b < RB; b++)
        for (int h = 0; h < RH; h++) {
            double S[RS][RS] = {{0}};
            for (int t = 0; t < RT; t++) {
                int o = ((b * RT + t) * RH + h) * RS;
                double a = exp(rla[(b * RT + t) * RH + h]);
                for (int i = 0; i < RS; i++) {
                    double y = 0;
                    for (int j = 0; j < RS; j++) {
                        S[i][j] = a * S[i][j] + (double)rv[o + i] * rk[o + j];
                        y += S[i][j] * rq[o + j];
                    }
                    if (yout) yout[o + i] = y;
                    L += y * rgy[o + i];
                }
            }
        }
    return L;
}

static void check_retention(void) {
    int n = RB * RT * RD, na = RB * RT * RH;
    for (int i = 0; i < n; i++) {
        rq[i] = r01() - 0.5f; rk[i] = r01() - 0.5f; rv[i] = r01() - 0.5f; rgy[i] = r01() - 0.5f;
    }
    for (int i = 0; i < na; i++) rla[i] = -0.5f * r01();
    static float y[RB * RT * RD], dq[RB * RT * RD], dk[RB * RT * RD], dv[RB * RT * RD], dla[RB * RT * RH];
    static double yr[RB * RT * RD];
    retention_fwd(rq, rk, rv, rla, y, RB, RT, RH, RS);
    ret_ref(yr);
    fwd_check("retention fwd (max abs err / max)", y, yr, n);
    if (retention_bwd(rq, rk, rv, rla, rgy, dq, dk, dv, dla, RB, RT, RH, RS)) report("retention bwd rc", 1, 0, 0);
    fd_check("retention d/dq", rq, dq, n, ret_ref);
    fd_check("retention d/dk", rk, dk, n, ret_ref);
    fd_check("retention d/dv", rv, dv, n, ret_ref);
    fd_check("retention d/dla", rla, dla, na, ret_ref);
}

int main(void) {
    srand(1);
    check_ssm();
    check_delta();
    check_linear();
    check_retention();
    printf(fails ? "FAIL: %d checks\n" : "all ok (%d failures)\n", fails);
    return fails != 0;
}
