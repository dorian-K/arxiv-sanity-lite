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

#define API_VERSION 2
int fastlr_version(void) { return API_VERSION; }

/* the own rows (the liked papers, few, with most of the weight) are visited this many times per pass, at
   random places in it: still coordinate descent on the same problem, but the variables that move most get
   more steps. On 657k papers: ~20% less time to the same tolerance for a single paper (4; 2 and 8 gained
   less). Only for a few own rows: with 30 (a tag) the fit stopped at a visibly different point (top 100: 90
   the same) */
#define OWN_VISITS 4
#define OWN_VISITS_MAX_N 4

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

/* the training rows in compact arrays, so the passes read them in order */
typedef struct {
    int n, nt, d;
    float *V, *E;
    int32_t *I;
    int64_t *P;
    double *xx;
} rowset;

static void rowset_free(rowset *s) {
    if (!s) return;
    free(s->V); free(s->I); free(s->P); free(s->E); free(s->xx); free(s);
}

/* gathers rows (corpus row numbers) of the sparse block (nt columns; 0: none) and the dense block
   (d columns, times alpha; 0: none), with each row's squared norm plus 1 for the intercept */
static rowset *gather(const float *data, const int32_t *indices, const void *indptr, int ptr64, int nt,
                      const float *emb, int d, float alpha, const int64_t *rows, int n) {
    const int32_t *p32 = indptr;
    const int64_t *p64 = indptr;
#define PTR(r) (ptr64 ? p64[(r)] : (int64_t)p32[(r)])
    int64_t nnz = 0;
    if (nt)
        for (int i = 0; i < n; i++) nnz += PTR(rows[i] + 1) - PTR(rows[i]);
    rowset *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->n = n; s->nt = nt; s->d = d;
    s->V = malloc(sizeof(float) * (nnz + 1));
    s->I = malloc(sizeof(int32_t) * (nnz + 1));
    s->P = malloc(sizeof(int64_t) * (n + 1));
    s->E = malloc(sizeof(float) * ((size_t)n * d + 1));
    s->xx = malloc(sizeof(double) * (n + 1));
    if (!s->V || !s->I || !s->P || !s->E || !s->xx) { rowset_free(s); return NULL; }
    s->P[0] = 0;
    for (int i = 0; i < n; i++) {
        int64_t o = s->P[i], len = 0;
        if (nt) {
            int64_t a = PTR(rows[i]);
            len = PTR(rows[i] + 1) - a;
            memcpy(s->V + o, data + a, sizeof(float) * len);
            memcpy(s->I + o, indices + a, sizeof(int32_t) * len);
        }
        s->P[i + 1] = o + len;
        double sq = 1.0;  /* the intercept's constant feature */
        for (int64_t k = o; k < o + len; k++) sq += (double)s->V[k] * s->V[k];
        float *Ei = s->E + (size_t)i * d;
        const float *er = emb ? emb + rows[i] * (int64_t)d : NULL;
        for (int j = 0; j < d; j++) {
            Ei[j] = alpha * er[j];
            sq += (double)Ei[j] * Ei[j];
        }
        s->xx[i] = sq;
    }
    return s;
#undef PTR
}

/* a fixed set of rows (the random papers every fit compares against), gathered once and reused by
   fastlr_train; NULL out of memory. Free it with fastlr_set_free */
void *fastlr_set_new(const float *data, const int32_t *indices, const void *indptr, int ptr64, int nt,
                     const float *emb, int d, float alpha, const int64_t *rows, int n) {
    return gather(data, indices, indptr, ptr64, nt, emb, d, alpha, rows, n);
}

void fastlr_set_free(void *set) { rowset_free(set); }

/*
 * trains on the n rows given (corpus row numbers rows, labels y = +1 / -1, cw = C times each row's sample
 * weight) plus, if set is not NULL, the rows of a prepared set (all with label y_set and weight cw_set)
 * except those flagged in skip (may be NULL). nt, d, alpha as for fastlr_set_new (a set must have been made
 * with the same). indptr is int32 (ptr64 = 0) or int64. eps: stop when the largest projected gradient of a
 * pass is below it (sklearn's tol). seed: the order rows are visited in each pass.
 * Writes nt + d weights to w and the intercept to b; returns the number of passes, or -1 out of memory.
 */
/* an AVX2/FMA copy for CPUs that have it, picked when the library loads (the inlined dot products go with it) */
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target_clones("arch=x86-64-v3", "default")))
#endif
int fastlr_train(const float *data, const int32_t *indices, const void *indptr, int ptr64, int nt,
                 const float *emb, int d, float alpha,
                 const int64_t *rows, const double *y, const double *cw, int n,
                 const void *set, const uint8_t *skip, double y_set, double cw_set,
                 double eps, int max_iter, uint32_t seed, float *w, double *b) {
    const rowset *S = set;
    rowset *O = gather(data, indices, indptr, ptr64, nt, emb, d, alpha, rows, n);
    int ns = S ? S->n : 0, m = n + ns;  /* own rows first, then the set's */
    double *al = malloc(sizeof(double) * 2 * (m + 1)), *Y = malloc(sizeof(double) * (m + 1)), *CW = malloc(sizeof(double) * (m + 1));
    const float **Vr = malloc(sizeof(float *) * (m + 1)), **Er = malloc(sizeof(float *) * (m + 1));
    const int32_t **Ir = malloc(sizeof(int32_t *) * (m + 1));
    int64_t *len = malloc(sizeof(int64_t) * (m + 1));
    double *xx = malloc(sizeof(double) * (m + 1));
    int *ord = malloc(sizeof(int) * (m + 1 + (size_t)n * (OWN_VISITS - 1)));
    float *we = calloc((size_t)d + 1, sizeof(float));
    int ok = O && al && Y && CW && Vr && Er && Ir && len && xx && ord && we;
    int it = -1;
    if (ok) {
        float *wt = w;  /* the sparse block's weights live in the output directly */
        memset(w, 0, sizeof(float) * ((size_t)nt + d));
        double wb = 0.0;
        int cnt = 0;
        for (int i = 0; i < m; i++) {
            const rowset *R = i < n ? O : S;
            int r = i < n ? i : i - n;
            if (i >= n && skip && skip[r]) continue;
            Y[i] = i < n ? y[i] : y_set;
            CW[i] = i < n ? cw[i] : cw_set;
            Vr[i] = R->V + R->P[r]; Ir[i] = R->I + R->P[r]; len[i] = R->P[r + 1] - R->P[r];
            Er[i] = R->E + (size_t)r * d; xx[i] = R->xx[r];
            /* start every alpha near 0 (liblinear's initial point) and w from it */
            al[2 * i] = fmin(0.001 * CW[i], 1e-8);
            al[2 * i + 1] = CW[i] - al[2 * i];
            ord[cnt++] = i;
            for (int v = 1; i < n && n <= OWN_VISITS_MAX_N && v < OWN_VISITS; v++) ord[cnt++] = i;
            float c = (float)(Y[i] * al[2 * i]);
            for (int64_t k = 0; k < len[i]; k++) wt[Ir[i][k]] += c * Vr[i][k];
            for (int j = 0; j < d; j++) we[j] += c * Er[i][j];
            wb += c;
        }
        double innereps = 1e-2, innereps_min = fmin(1e-8, eps);
        uint32_t st = seed ? seed : 1;
        it = 0;
        while (it < max_iter && cnt) {
            for (int i = 0; i < cnt; i++) {  /* a fresh order each pass */
                int j = i + (int)(xorshift(&st) % (uint32_t)(cnt - i));
                int t = ord[i]; ord[i] = ord[j]; ord[j] = t;
            }
            int newton_iter = 0;
            double Gmax = 0.0;
            for (int s = 0; s < cnt; s++) {
                int i = ord[s];
                const float *Ei = Er[i];
                double yi = Y[i], C = CW[i], a = xx[i];
                double bb = yi * ((double)sdot(wt, Vr[i], Ir[i], len[i]) + ddot(we, Ei, d) + wb);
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
                    for (int64_t k = 0; k < len[i]; k++) wt[Ir[i][k]] += c * Vr[i][k];
#pragma omp simd
                    for (int j = 0; j < d; j++) we[j] += c * Ei[j];
                    wb += c;
                }
            }
            it++;
            if (Gmax < eps) break;
            if (newton_iter <= cnt / 10) innereps = fmax(innereps_min, 0.1 * innereps);
        }
        memcpy(w + nt, we, sizeof(float) * d);
        *b = wb;
    }
    rowset_free(O);
    free(al); free(Y); free(CW); free(Vr); free(Er); free(Ir); free(len); free(xx); free(ord); free(we);
    return it;
}
