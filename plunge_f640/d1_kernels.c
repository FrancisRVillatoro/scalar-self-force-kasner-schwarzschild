/*
 * C version of the numerical kernels of plunge.py (march, column_extract and r_at), for machines
 * without Numba.  The update of each cell is the same expression as in plunge.py.
 * Arrays are C-contiguous: init_row, prev, newv [nl][NU1]; init_col, vP, vM, dP, dM [nl][NV1];
 * cbuf [nl][NU1][2*nside]; NU1 = NU + 1 nodes in a, NV1 = NV + 1 nodes in b.
 * Build:  gcc -O3 -fopenmp -fPIC -shared -o libd1.so d1_kernels.c -lm
 *
 * Organization of march_c.  The lines of constant b are advanced in batches of K lines.  For each batch
 * the coefficients of its cells are computed first (in parallel over the columns).  The modes are then
 * split into groups of G <= 16 modes whose recurrences are interleaved (this hides the latency of each
 * recurrence); the groups are shared among the threads, and each group advances the K lines of the batch
 * over successive chunks of C nodes, keeping the chunk of every line in a small buffer.  Only the first
 * and the last line of a batch are stored over the whole range of nodes, which divides the memory traffic
 * of the lines by K.  The value computed in each cell does not depend on K, C, G or the number of threads.
 *
 * Inside the horizon r(a, b) is obtained by Newton iterations started from the value in the same column
 * on the previous line (from the expansion of h(r) for small r on the first line).  Compiling with
 * -DGEO_REF uses instead the fixed start r = 1 of plunge.py; both choices give r to rounding error, and
 * GEO_REF serves only to check that the batched march reproduces the line-by-line march exactly.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static double r_from_rstar(double rs)
{
    /* r(rstar) for r > 2 (M = 1): y = r/2 - 1, z = ln y, e^z + z = c = rstar/2 - 1 */
    double c = rs / 2.0 - 1.0, z;
    if (c > 2.0)
        z = log(c - log(c));
    else if (c > -30.0)
        z = c - 0.5 * exp(c < 0.0 ? c : 0.0);
    else
        z = c;
    for (int it = 0; it < 80; it++) {
        double ez = exp(z);
        double dz = (ez + z - c) / (ez + 1.0);
        z -= dz;
        if (fabs(dz) < 1e-15 * (1.0 > fabs(z) ? 1.0 : fabs(z)))
            break;
    }
    return 2.0 * (1.0 + exp(z));
}

static double r_of_d(double d, double rguess)
{
    /* Newton for h(r) = d, h(r) = 16 [1 - (1 - r/2) e^{r/2}], h' = 4 r e^{r/2};
       a guess outside (0, 2) selects the start sqrt(d/2) from h = 2 r^2 + O(r^3) */
    double r = rguess;
    if (r <= 0.0 || r >= 2.0) {
        r = sqrt((d > 1e-300 ? d : 1e-300) / 2.0);
        if (r > 1.9)
            r = 1.9;
    }
    for (int it = 0; it < 100; it++) {
        double x = 0.5 * r, ex = exp(x), hh;
        if (x < 0.3) {
            double acc = 0.0, term = x * x / 2.0;
            for (int n = 2; n < 40; n++) {
                acc += (n - 1) * term;
                term *= x / (n + 1);
#ifndef GEO_REF
                if (n * term < 1e-17 * acc)
                    break;
#endif
            }
            hh = 16.0 * acc;
        } else {
            hh = 16.0 * (-(ex - 1.0) + x * ex);
        }
        double dh = 4.0 * r * ex;
        double dr = (hh - d) / dh;
        double rn = r - dr;
        if (rn <= 0.0)
            rn = 0.5 * r;
        if (rn >= 2.0)
            rn = 0.5 * (r + 2.0);
        if (fabs(rn - r) < 1e-15 * r) {
            r = rn;
            break;
        }
        r = rn;
    }
    return r;
}

static double r_at(double a, double b, double rguess)
{
    if (a > 4.0) {
        double rs = 2.0 * (log(a / 4.0 - 1.0) - b / 4.0);
        return r_from_rstar(rs);
    }
    double d = 16.0 * (-expm1(-b / 4.0) + 0.25 * a * exp(-b / 4.0));
    return r_of_d(d, rguess);
}

void r_at_vec(int64_t n, const double *a, const double *b, double *out)
{
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++)
        out[k] = r_at(a[k], b[k], 1.0);
}

static void lag_val_der(const double *xs, const double *ys, int n, double x, double *val, double *der)
{
    double v = 0.0, dsum = 0.0;
    for (int k = 0; k < n; k++) {
        double L = 1.0;
        for (int m = 0; m < n; m++)
            if (m != k)
                L *= (x - xs[m]) / (xs[k] - xs[m]);
        double dL = 0.0;
        for (int p = 0; p < n; p++) {
            if (p == k)
                continue;
            double t = 1.0 / (xs[k] - xs[p]);
            for (int m = 0; m < n; m++)
                if (m != k && m != p)
                    t *= (x - xs[m]) / (xs[k] - xs[m]);
            dL += t;
        }
        v += L * ys[k];
        dsum += dL * ys[k];
    }
    *val = v;
    *der = dsum;
}

#define KMAX 64

int march_c(int64_t nl, const double *ells, double q,
            int64_t NU1, const double *a, const double *uu,
            int64_t NV1, const double *b, double vc,
            int64_t nseg, const int64_t *seg_i, const int64_t *seg_j, const double *seg_Z,
            const double *init_col, const double *ap, const int64_t *istar,
            const int64_t *jstar_col, const int64_t *ilo, const int64_t *ihi, int64_t nside,
            int64_t K, int64_t Creq, double *prev, double *newv,
            double *vP, double *vM, double *dP, double *dM, double *cbuf)
{
    const int64_t NU = NU1 - 1, NV = NV1 - 1, w2 = 2 * nside;
    if (nside < 1 || nside > 16 || K < 1 || K > KMAX || Creq < 1)
        return -1;
    const int64_t C = (Creq < NU) ? Creq : NU;      /* nodes per chunk */
    const int64_t nth = omp_get_max_threads();
    int64_t G = (nl + nth - 1) / nth;
    if (G < 1) G = 1;
    if (G > 16) G = 16;
    const int64_t ngroups = (nl + G - 1) / G;
    const int64_t lb = C + 1;                       /* chunk of one line and mode: left neighbour + C nodes */
    const int64_t per_thread = K * G * lb + K * G * w2;
    double *g0 = malloc((size_t)(K * NU) * sizeof(double));
    double *g1 = malloc((size_t)(K * NU) * sizeof(double));
    double *rg = malloc((size_t)NU * sizeof(double));
    double *scr = malloc((size_t)(nth * per_thread) * sizeof(double));
    if (!g0 || !g1 || !rg || !scr) {
        free(g0); free(g1); free(rg); free(scr);
        return -2;
    }
    for (int64_t i = 0; i < NU; i++)
        rg[i] = 0.0;
    /* first line into the column buffer */
    for (int64_t i = ilo[0]; i <= ihi[0]; i++) {
        int64_t m = 0 - (jstar_col[i] - nside + 1);
        if (m >= 0 && m < w2)
            for (int64_t il = 0; il < nl; il++)
                cbuf[(il * NU1 + i) * w2 + m] = prev[il * NU1 + i];
    }
    int64_t ptr = 0, sp0[KMAX], sp1[KMAX];
    const double tstart = omp_get_wtime();
    const int64_t nbatch = (NV + K - 1) / K, report = (nbatch >= 10) ? nbatch / 10 : 0;   /* progress every 10 % */
    for (int64_t j0 = 0, nb = 0; j0 < NV; j0 += K, nb++) {
        const int64_t Kb = (j0 + K <= NV) ? K : NV - j0;
        if (report > 0 && nb % report == 0) {
            fprintf(stderr, "march: line %lld of %lld, %.0f s\n", (long long)j0, (long long)NV, omp_get_wtime() - tstart);
            fflush(stderr);
        }
        /* coefficients of the cells between the lines j0 + k and j0 + k + 1, k < Kb */
        #pragma omp parallel for schedule(dynamic, 256)
        for (int64_t i = 0; i < NU; i++) {
            const int outside = !isnan(uu[i]) && !isnan(uu[i + 1]);
            for (int64_t k = 0; k < Kb; k++) {
                const int64_t j = j0 + k;
                const double bm = 0.5 * (b[j] + b[j + 1]), db = b[j] - b[j + 1];
                const double vm = vc - bm;
                double r;
                if (outside) {
                    double um = 0.5 * (uu[i] + uu[i + 1]), du = uu[i + 1] - uu[i];
                    r = r_from_rstar(0.5 * (vm - um));
                    double f = 1.0 - 2.0 / r;
                    g1[k * NU + i] = f * du * db / (16.0 * r * r);
                    g0[k * NU + i] = f * du * db / (8.0 * r * r * r);
                } else {
                    double am = 0.5 * (a[i] + a[i + 1]), da = a[i] - a[i + 1];
#ifdef GEO_REF
                    r = r_at(am, bm, 1.0);
#else
                    r = r_at(am, bm, rg[i]);
                    rg[i] = r;
#endif
                    double ex = exp(-bm / 4.0 - r / 2.0);
                    g1[k * NU + i] = da * db * ex / (8.0 * r * r * r);
                    g0[k * NU + i] = da * db * ex / (4.0 * r * r * r * r);
                }
            }
        }
        /* worldline segments of each line of the batch (sorted by line, then by column) */
        for (int64_t k = 0; k < Kb; k++) {
            sp0[k] = ptr;
            while (ptr < nseg && seg_j[ptr] == j0 + k)
                ptr++;
            sp1[k] = ptr;
        }
        const double *base = (nb % 2 == 0) ? prev : newv;    /* line j0, all nodes */
        double *fin = (nb % 2 == 0) ? newv : prev;           /* line j0 + Kb, all nodes */
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t gi = 0; gi < ngroups; gi++) {
            /* Lb[(k G + t) lb + m]: node s - 1 + m of line j0 + k + 1, mode l0 + t (s = first node of the chunk);
               Eb[(k G + t) w2 + m]: node istar - nside + 1 + m of that line (extraction window) */
            double *Lb = scr + (int64_t)omp_get_thread_num() * per_thread;
            double *Eb = Lb + K * G * lb;
            const int64_t l0 = gi * G;
            const int64_t ng = (l0 + G <= nl) ? G : nl - l0;
            double ll1[16], srcfac[16];
            int64_t kk[KMAX];
            for (int64_t t = 0; t < ng; t++) {
                const double ell = ells[l0 + t];
                ll1[t] = ell * (ell + 1.0);
                srcfac[t] = (2.0 * ell + 1.0) * 0.5 * q;
            }
            for (int64_t k = 0; k < Kb; k++) {
                const int64_t js = j0 + k + 1, ist = istar[js];
                const int doext = (ist - nside + 1 >= 0) && (ist + nside <= NU);
                kk[k] = sp0[k];
                for (int64_t t = 0; t < ng; t++) {
                    const double v0 = init_col[(l0 + t) * NV1 + js];       /* node 0 */
                    Lb[(k * G + t) * lb] = v0;
                    if (doext && ist - nside + 1 == 0)
                        Eb[(k * G + t) * w2] = v0;
                    if (ilo[js] <= 0 && 0 <= ihi[js]) {
                        const int64_t mm = js - (jstar_col[0] - nside + 1);
                        if (mm >= 0 && mm < w2)
                            cbuf[((l0 + t) * NU1) * w2 + mm] = v0;
                    }
                }
            }
            for (int64_t s = 1; s <= NU; s += C) {
                const int64_t e = (s + C <= NU1) ? s + C : NU1;        /* nodes s .. e - 1 */
                const int64_t n = e - s;
                for (int64_t k = 0; k < Kb; k++) {
                    const int64_t js = j0 + k + 1;
                    const double *pv[16];
                    double *nw[16];
                    for (int64_t t = 0; t < ng; t++) {
                        pv[t] = (k == 0) ? base + (l0 + t) * NU1 + (s - 1) : Lb + ((k - 1) * G + t) * lb;
                        nw[t] = Lb + (k * G + t) * lb;
                    }
                    int64_t kc = kk[k];
                    const int64_t kend = sp1[k];
                    for (int64_t m = 0; m < n; m++) {
                        const int64_t i = s - 1 + m;                      /* cell between nodes i and i + 1 */
                        double zb = 0.0;
                        int has = 0;
                        if (kc < kend && seg_i[kc] == i) {
                            zb = seg_Z[kc];
                            has = 1;
                            kc++;
                        }
                        const double g0i = g0[k * NU + i], g1i = g1[k * NU + i];
                        for (int64_t t = 0; t < ng; t++) {
                            double g = g0i + ll1[t] * g1i;
                            double Z = has ? srcfac[t] * zb : 0.0;
                            nw[t][m + 1] = ((nw[t][m] + pv[t][m + 1]) * (1.0 - g) - pv[t][m] * (1.0 + g) + Z) / (1.0 + g);
                        }
                    }
                    kk[k] = kc;
                    /* new nodes s .. e - 1 into the extraction window and the column buffer */
                    const int64_t ist = istar[js];
                    if ((ist - nside + 1 >= 0) && (ist + nside <= NU)) {
                        const int64_t ws = ist - nside + 1;
                        const int64_t lo = (ws > s) ? ws : s, hi = (ws + w2 < e) ? ws + w2 : e;
                        for (int64_t nd = lo; nd < hi; nd++)
                            for (int64_t t = 0; t < ng; t++)
                                Eb[(k * G + t) * w2 + (nd - ws)] = nw[t][nd - s + 1];
                    }
                    {
                        const int64_t lo = (ilo[js] > s) ? ilo[js] : s, hi = (ihi[js] < e - 1) ? ihi[js] : e - 1;
                        for (int64_t nd = lo; nd <= hi; nd++) {
                            const int64_t mm = js - (jstar_col[nd] - nside + 1);
                            if (mm >= 0 && mm < w2)
                                for (int64_t t = 0; t < ng; t++)
                                    cbuf[((l0 + t) * NU1 + nd) * w2 + mm] = nw[t][nd - s + 1];
                        }
                    }
                }
                /* last line of the batch over all nodes; left neighbours of the next chunk */
                for (int64_t t = 0; t < ng; t++)
                    memcpy(fin + (l0 + t) * NU1 + s, Lb + ((Kb - 1) * G + t) * lb + 1, (size_t)n * sizeof(double));
                for (int64_t k = 0; k < Kb; k++)
                    for (int64_t t = 0; t < ng; t++)
                        Lb[(k * G + t) * lb] = Lb[(k * G + t) * lb + n];
            }
            for (int64_t t = 0; t < ng; t++)
                fin[(l0 + t) * NU1] = init_col[(l0 + t) * NV1 + j0 + Kb];
            /* one-sided values and derivatives at the crossing of each line */
            for (int64_t k = 0; k < Kb; k++) {
                const int64_t js = j0 + k + 1, ist = istar[js];
                if (!((ist - nside + 1 >= 0) && (ist + nside <= NU)))
                    continue;
                for (int64_t t = 0; t < ng; t++) {
                    const int64_t il = l0 + t;
                    const double *E = Eb + (k * G + t) * w2;
                    double xs[16], ys[16], v1, d1, v2, d2;
                    for (int64_t m = 0; m < nside; m++) {
                        xs[m] = a[ist - m] - ap[js];
                        ys[m] = E[nside - 1 - m];
                    }
                    lag_val_der(xs, ys, (int)nside, 0.0, &v1, &d1);
                    vP[il * NV1 + js] = v1;
                    dP[il * NV1 + js] = d1;
                    for (int64_t m = 0; m < nside; m++) {
                        xs[m] = a[ist + 1 + m] - ap[js];
                        ys[m] = E[nside + m];
                    }
                    lag_val_der(xs, ys, (int)nside, 0.0, &v2, &d2);
                    vM[il * NV1 + js] = v2;
                    dM[il * NV1 + js] = d2;
                }
            }
        }
    }
    free(g0); free(g1); free(rg); free(scr);
    return 0;
}

int column_extract_c(int64_t nl, int64_t NU1, int64_t NV1, const double *cbuf, const double *b,
                     const double *bp_col, const int64_t *jstar_col, int64_t nside,
                     double *cP, double *cM, double *cdP, double *cdM)
{
    const int64_t NV = NV1 - 1, w2 = 2 * nside;
    if (nside > 16)
        return -1;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t il = 0; il < nl; il++) {
        double xs[16], ys[16], v1, d1, v2, d2;
        for (int64_t i = 0; i < NU1; i++) {
            int64_t js = jstar_col[i];
            if (js - nside + 1 < 0 || js + nside > NV)
                continue;
            const double *cb = cbuf + (il * NU1 + i) * w2;
            int ok = 1;
            for (int64_t m = 0; m < w2; m++)
                if (isnan(cb[m]))
                    ok = 0;
            if (!ok)
                continue;
            for (int64_t m = 0; m < nside; m++) {
                xs[m] = b[js + 1 + m] - bp_col[i];
                ys[m] = cb[nside + m];
            }
            lag_val_der(xs, ys, (int)nside, 0.0, &v1, &d1);
            cP[il * NU1 + i] = v1;
            cdP[il * NU1 + i] = d1;
            for (int64_t m = 0; m < nside; m++) {
                xs[m] = b[js - m] - bp_col[i];
                ys[m] = cb[nside - 1 - m];
            }
            lag_val_der(xs, ys, (int)nside, 0.0, &v2, &d2);
            cM[il * NU1 + i] = v2;
            cdM[il * NU1 + i] = d2;
        }
    }
    return 0;
}
