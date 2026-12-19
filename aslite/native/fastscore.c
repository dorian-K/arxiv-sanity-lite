/*
 * Scoring for the two-stage ranking (aslite/scoring.py): the rough pass over the int8 index, which picks
 * the shortlist in one pass without sorting, and the exact scores of chosen rows. Single-threaded. The
 * rough pass uses AVX2 when the CPU has it (chosen at run time, so one build runs everywhere).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define API_VERSION 1
int fastscore_version(void) { return API_VERSION; }

/* the rough pass reads its rows in order, and asks for each one's memory ROUGH_AHEAD rows early, whether
   ok or not (on 657k x 256 int8 the scan took ~30% less time; skipping the rows ok leaves out did more).
   Asking only for ok rows, or for the next ROUGH_AHEAD ok rows, was no faster */
enum { ROUGH_AHEAD = 16 };
#define ROUGH_PREFETCH(x, i)                                                                              \
    if ((i) + ROUGH_AHEAD < n)                                                                            \
        for (int o = 0; o < dims; o += 64) __builtin_prefetch((x) + ROUGH_AHEAD * (int64_t)dims + o)

/* rough scores of rows lo..lo+n-1 into s; rows left out by ok (ok[i] == 0) aren't read and get INT32_MIN */
static void rough_plain(const int8_t *index, int dims, int64_t lo, int64_t n, const uint8_t *ok, const int8_t *q,
                        int32_t *s) {
    for (int64_t i = 0; i < n; i++) {
        if (ok && !ok[i]) {
            s[i] = INT32_MIN;
            continue;
        }
        const int8_t *x = index + (lo + i) * (int64_t)dims;
        ROUGH_PREFETCH(x, i);
        int32_t acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int j = 0; j < dims; j++) acc += (int16_t)x[j] * (int16_t)q[j];
        s[i] = acc;
    }
}

#if defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx2"))) static void rough_avx2(const int8_t *index, int dims, int64_t lo, int64_t n,
                                                       const uint8_t *ok, const int8_t *q, int32_t *s) {
    __m256i qv[16];  /* dims <= 256, a multiple of 16 */
    for (int b = 0; b < dims / 16; b++) qv[b] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(q + 16 * b)));
    for (int64_t i = 0; i < n; i++) {
        if (ok && !ok[i]) {
            s[i] = INT32_MIN;
            continue;
        }
        const int8_t *x = index + (lo + i) * (int64_t)dims;
        ROUGH_PREFETCH(x, i);
        __m256i acc = _mm256_setzero_si256();
        for (int b = 0; b < dims / 16; b++)
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x + 16 * b))), qv[b]));
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xb1));
        s[i] = _mm_cvtsi128_si32(h);
    }
}
#endif

/*
 * rough scores of rows [lo, hi) of the int8 index (dims per row) against the int8 query q, among rows with
 * ok[r - lo] != 0 (ok may be NULL: all). Writes the positions (r - lo) of about the k best, at least k
 * when there are that many, to out (room for cap) and returns how many; -1 out of memory. The cut comes
 * from a histogram of the scores: everything at or above the bin holding the k-th best is taken.
 */
int64_t fastscore_rough_top(const int8_t *index, int dims, int64_t lo, int64_t hi, const uint8_t *ok,
                            const int8_t *q, int64_t k, int64_t *out, int64_t cap) {
    /* one buffer per thread, kept between calls: a fresh 2.6 MB each time cost page faults */
    static __thread int32_t *s = NULL;
    static __thread int64_t s_cap = 0;
    int64_t n = hi - lo;
    if (n > s_cap) {
        free(s);
        s = malloc(sizeof(int32_t) * (n ? n : 1));
        s_cap = s ? n : 0;
        if (!s) return -1;
    }
#if defined(__x86_64__)
    if (dims % 16 == 0 && dims <= 256 && __builtin_cpu_supports("avx2"))
        rough_avx2(index, dims, lo, n, ok, q, s);
    else
#endif
        rough_plain(index, dims, lo, n, ok, q, s);
    /* the scores' range bounds the histogram: |score| <= 127 * 127 * dims */
    enum { BINS = 1 << 16 };
    static __thread int64_t *hist = NULL;
    if (!hist && !(hist = malloc(sizeof(int64_t) * BINS))) return -1;
    memset(hist, 0, sizeof(int64_t) * BINS);
    int64_t span = 2 * (int64_t)127 * 127 * dims + 1;
    int shift = 0;
    while ((span >> shift) >= BINS) shift++;
    int64_t off = (int64_t)127 * 127 * dims;
    for (int64_t i = 0; i < n; i++) {
        if (s[i] != INT32_MIN) hist[(s[i] + off) >> shift]++;
    }
    int64_t seen = 0;
    int b = BINS - 1;
    for (; b > 0; b--) {
        seen += hist[b];
        if (seen >= k) break;
    }
    int64_t cut = ((int64_t)b << shift) - off, m = 0;
    for (int64_t i = 0; i < n && m < cap; i++)
        if (s[i] != INT32_MIN && s[i] >= cut) out[m++] = i;
    return m;
}

/* exact scores of the given rows: the sparse block (csr; int32 or int64 indptr) . wt + alpha * emb row . we + b.
   The rows are scattered over a big array: each one's memory is asked for a few rows ahead. */
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target_clones("arch=x86-64-v3", "default")))
#endif
void fastscore_rows(const float *data, const int32_t *indices, const void *indptr, int ptr64, int nt,
                    const float *emb, int d, float alpha, const float *wt, const float *we, double b,
                    const int64_t *rows, int64_t n, double *out) {
    const int32_t *p32 = indptr;
    const int64_t *p64 = indptr;
    enum { AHEAD = 8 };
    for (int64_t i = 0; i < n; i++) {
        if (i + AHEAD < n) {
            int64_t rp = rows[i + AHEAD];
            if (d) {
                const char *ep = (const char *)(emb + rp * (int64_t)d);
                for (int o = 0; o < d * 4; o += 64) __builtin_prefetch(ep + o);
            }
            if (nt) {
                int64_t a = ptr64 ? p64[rp] : p32[rp], z = ptr64 ? p64[rp + 1] : p32[rp + 1];
                for (int64_t o = a; o < z; o += 16) {
                    __builtin_prefetch(data + o);
                    __builtin_prefetch(indices + o);
                }
            }
        }
        int64_t r = rows[i];
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        if (nt) {
            int64_t k = ptr64 ? p64[r] : p32[r], z = ptr64 ? p64[r + 1] : p32[r + 1];
            for (; k + 4 <= z; k += 4) {
                s0 += data[k] * wt[indices[k]];
                s1 += data[k + 1] * wt[indices[k + 1]];
                s2 += data[k + 2] * wt[indices[k + 2]];
                s3 += data[k + 3] * wt[indices[k + 3]];
            }
            for (; k < z; k++) s0 += data[k] * wt[indices[k]];
        }
        float e = 0.f;
        if (d) {
            const float *er = emb + r * (int64_t)d;
#pragma omp simd reduction(+ : e)
            for (int j = 0; j < d; j++) e += er[j] * we[j];
        }
        out[i] = (double)((s0 + s1) + (s2 + s3)) + (double)alpha * e + b;
    }
}
