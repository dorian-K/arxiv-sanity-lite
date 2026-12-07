/*
 * L2-regularized logistic regression, trained in the dual: liblinear's solve_l2r_lr_dual (Hsieh et al.,
 * "Dual coordinate descent methods for logistic regression and maximum entropy models", 2011), which is
 * what sklearn's LogisticRegression(solver='liblinear', dual=True) runs. The optimum is unique, so this
 * gives the same model up to the stopping tolerance; it is faster because it reads the training rows
 * straight from the corpus arrays (no scipy matrix built per fit), keeps them compact while it iterates,
 * and works in float32 with vectorized dense loops. Single-threaded on purpose.
 *
 * A row is a sparse block (csr: data, indices, indptr of the whole corpus; nt columns, nt = 0 for none)
 * followed by a dense block (emb, d columns per row, scaled by alpha; d = 0 for none) and a constant 1
 * for the intercept (regularized like the weights, as liblinear does with intercept_scaling = 1).
 * Built by build.py; loaded and checked by __init__.py.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define API_VERSION 1
int fastlr_version(void) { return API_VERSION; }

static inline uint32_t xorshift(uint32_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

/* sparse dot product: four accumulators instead of one dependent chain (and no vector gathers, which
   are slow on many cores) */
static inline float sdot(const float *w, const float *v, const int32_t *ix, int64_t n) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        a0 += w[ix[k]] * v[k];
        a1 += w[ix[k + 1]] * v[k + 1];
        a2 += w[ix[k + 2]] * v[k + 2];
        a3 += w[ix[k + 3]] * v[k + 3];
    }
    for (; k < n; k++) a0 += w[ix[k]] * v[k];
    return (a0 + a1) + (a2 + a3);
}

static inline float ddot(const float *a, const float *b, int d) {
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (int j = 0; j < d; j++) s += a[j] * b[j];
    return s;
}

/*
 * rows: the n training rows (corpus row numbers); y: +1 / -1; cw: C times each row's sample weight.
 * indptr is int32 (ptr64 = 0) or int64 (ptr64 = 1). eps: stop when the largest projected gradient of a
 * pass is below it (sklearn's tol). seed: the order rows are visited in each pass.
 * Writes nt + d weights to w and the intercept to b; returns the number of passes, or -1 out of memory.
 */
int fastlr_train(const float *data, const int32_t *indices, const void *indptr, int ptr64, int nt,
                 const float *emb, int d, float alpha,
                 const int64_t *rows, const double *y, const double *cw, int n,
                 double eps, int max_iter, uint32_t seed, float *w, double *b) {
    const int32_t *p32 = indptr;
    const int64_t *p64 = indptr;
#define PTR(r) (ptr64 ? p64[(r)] : (int64_t)p32[(r)])
    int64_t nnz = 0;
    if (nt)
        for (int i = 0; i < n; i++) nnz += PTR(rows[i] + 1) - PTR(rows[i]);
    float *V = malloc(sizeof(float) * (nnz + 1));
    int32_t *I = malloc(sizeof(int32_t) * (nnz + 1));
    int64_t *P = malloc(sizeof(int64_t) * (n + 1));
    float *E = malloc(sizeof(float) * ((size_t)n * d + 1));
    float *we = calloc((size_t)d + 1, sizeof(float));
    double *al = malloc(sizeof(double) * 2 * n), *xx = malloc(sizeof(double) * n);
    int *ord = malloc(sizeof(int) * n);
    if (!V || !I || !P || !E || !we || !al || !xx || !ord) {
        free(V); free(I); free(P); free(E); free(we); free(al); free(xx); free(ord);
        return -1;
    }
    float *wt = w;  /* the sparse block's weights live in the output directly */
    memset(w, 0, sizeof(float) * ((size_t)nt + d));
    double wb = 0.0;

    /* gather the training rows, start every alpha near 0 (liblinear's initial point) and w from it */
    P[0] = 0;
    for (int i = 0; i < n; i++) {
        int64_t o = P[i], len = 0;
        if (nt) {
            int64_t a = PTR(rows[i]);
            len = PTR(rows[i] + 1) - a;
            memcpy(V + o, data + a, sizeof(float) * len);
            memcpy(I + o, indices + a, sizeof(int32_t) * len);
        }
        P[i + 1] = o + len;
        float *Ei = E + (size_t)i * d;
        const float *er = emb ? emb + rows[i] * (int64_t)d : NULL;
        double sq = 1.0;  /* the intercept's constant feature */
        for (int64_t k = o; k < P[i + 1]; k++) sq += (double)V[k] * V[k];
        for (int j = 0; j < d; j++) {
            Ei[j] = alpha * er[j];
            sq += (double)Ei[j] * Ei[j];
        }
        xx[i] = sq;
        al[2 * i] = fmin(0.001 * cw[i], 1e-8);
        al[2 * i + 1] = cw[i] - al[2 * i];
        ord[i] = i;
        float c = (float)(y[i] * al[2 * i]);
        for (int64_t k = o; k < P[i + 1]; k++) wt[I[k]] += c * V[k];
        for (int j = 0; j < d; j++) we[j] += c * Ei[j];
        wb += c;
    }

    double innereps = 1e-2, innereps_min = fmin(1e-8, eps);
    uint32_t st = seed ? seed : 1;
    int it = 0;
    while (it < max_iter) {
        for (int i = 0; i < n; i++) {  /* a fresh order each pass */
            int j = i + (int)(xorshift(&st) % (uint32_t)(n - i));
            int t = ord[i]; ord[i] = ord[j]; ord[j] = t;
        }
        int newton_iter = 0;
        double Gmax = 0.0;
        for (int s = 0; s < n; s++) {
            int i = ord[s];
            const float *Ei = E + (size_t)i * d;
            double yi = y[i], C = cw[i], a = xx[i];
            double bb = yi * ((double)sdot(wt, V + P[i], I + P[i], P[i + 1] - P[i]) + ddot(we, Ei, d) + wb);
            int i1 = 2 * i, i2 = 2 * i + 1, sign = 1;
            if (0.5 * a * (al[i2] - al[i1]) + bb < 0) { i1 = 2 * i + 1; i2 = 2 * i; sign = -1; }
            double old = al[i1], z = old;
            if (C - z < 0.5 * C) z = 0.1 * z;
            double gp = a * (z - old) + sign * bb + log(z / (C - z));
            Gmax = fmax(Gmax, fabs(gp));
            int inner = 0;
            while (inner <= 100) {  /* a few Newton steps on this one variable */
                if (fabs(gp) < innereps) break;
                double gpp = a + C / (C - z) / z, tz = z - gp / gpp;
                z = tz <= 0 ? z * 0.1 : tz;
                gp = a * (z - old) + sign * bb + log(z / (C - z));
                newton_iter++;
                inner++;
            }
            if (inner > 0) {
                al[i1] = z;
                al[i2] = C - z;
                float c = (float)(sign * (z - old) * yi);
                for (int64_t k = P[i]; k < P[i + 1]; k++) wt[I[k]] += c * V[k];
#pragma omp simd
                for (int j = 0; j < d; j++) we[j] += c * Ei[j];
                wb += c;
            }
        }
        it++;
        if (Gmax < eps) break;
        if (newton_iter <= n / 10) innereps = fmax(innereps_min, 0.1 * innereps);
    }
    memcpy(w + nt, we, sizeof(float) * d);
    *b = wb;
    free(V); free(I); free(P); free(E); free(we); free(al); free(xx); free(ord);
    return it;
#undef PTR
}
