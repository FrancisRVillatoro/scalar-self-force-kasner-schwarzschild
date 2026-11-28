/*
 * Kasner modes at T = 1: C/OpenMP version of fastmodes.py.
 *
 * For each mode (A = k_z^2, B = k_perp^2) the variable chi = e^{-s} phi obeys
 *     chi'' = -2 chi' - (1 + A e^{a s} + B e^{b s}) chi + 4 pi,
 * and is integrated with DOP853 from the adiabatic start s0 (where A e^{a s0} + B e^{b s0} = Omega^2)
 * down to s = 0.  The step-size control, error estimator and arithmetic follow fastmodes._integrate
 * line by line; the Butcher tableau and error coefficients are passed in from SciPy.
 */
#include <math.h>
#include <stdint.h>

#define NS 12
static const double FOURPI = 4.0 * 3.14159265358979323846;

static inline void rhs(double s, double y0, double y1, double A, double B, double a, double b,
                       double *f0, double *f1)
{
    double O2 = A * exp(a * s) + B * exp(b * s);
    *f0 = y1;
    *f1 = -2.0 * y1 - (1.0 + O2) * y0 + FOURPI;
}

static double integrate(double s0, double y0, double y1, double A, double B, double a, double b,
                        double rtol, double atol, const double *Am, const double *Bv, const double *Cv,
                        const double *E3, const double *E5, int64_t *nsteps_out)
{
    double K0[NS + 1], K1[NS + 1];
    double t = s0, tf = 0.0, h, hs, f0, f1, fn0, fn1, yn0, yn1;
    int64_t nsteps = 0, nrej = 0;
    rhs(t, y0, y1, A, B, a, b, &f0, &f1);
    {
        double O = sqrt(A * exp(a * t) + B * exp(b * t) + 1.0);
        h = 0.05 / O;
        if (h > 0.01) h = 0.01;
    }
    while ((t - tf) > 1e-15) {
        if (h > (t - tf)) h = t - tf;
        hs = -h;
        K0[0] = f0; K1[0] = f1;
        for (int st = 1; st < NS; st++) {
            double dy0 = 0.0, dy1 = 0.0;
            for (int j = 0; j < st; j++) {
                dy0 += Am[st * NS + j] * K0[j];
                dy1 += Am[st * NS + j] * K1[j];
            }
            rhs(t + Cv[st] * hs, y0 + hs * dy0, y1 + hs * dy1, A, B, a, b, &K0[st], &K1[st]);
        }
        double n0 = 0.0, n1 = 0.0;
        for (int j = 0; j < NS; j++) {
            n0 += Bv[j] * K0[j];
            n1 += Bv[j] * K1[j];
        }
        yn0 = y0 + hs * n0; yn1 = y1 + hs * n1;
        rhs(t + hs, yn0, yn1, A, B, a, b, &fn0, &fn1);
        K0[NS] = fn0; K1[NS] = fn1;
        double sc0 = atol + rtol * fmax(fabs(y0), fabs(yn0));
        double sc1 = atol + rtol * fmax(fabs(y1), fabs(yn1));
        double e50 = 0.0, e51 = 0.0, e30 = 0.0, e31 = 0.0;
        for (int j = 0; j < NS + 1; j++) {
            e50 += E5[j] * K0[j]; e51 += E5[j] * K1[j];
            e30 += E3[j] * K0[j]; e31 += E3[j] * K1[j];
        }
        e50 /= sc0; e51 /= sc1; e30 /= sc0; e31 /= sc1;
        double e5n2 = e50 * e50 + e51 * e51;
        double e3n2 = e30 * e30 + e31 * e31;
        double err;
        if (e5n2 == 0.0 && e3n2 == 0.0) err = 0.0;
        else err = h * e5n2 / sqrt((e5n2 + 0.01 * e3n2) * 2.0);
        if (err < 1.0) {
            t = t + hs;
            y0 = yn0; y1 = yn1; f0 = fn0; f1 = fn1;
            nsteps++;
            double fac;
            if (err == 0.0) fac = 10.0;
            else { fac = 0.9 * pow(err, -1.0 / 8.0); if (fac > 10.0) fac = 10.0; }
            h = h * fac;
        } else {
            nrej++;
            double fac = 0.9 * pow(err, -1.0 / 8.0);
            if (fac < 0.2) fac = 0.2;
            h = h * fac;
        }
        if (nsteps + nrej > 5000000) { nsteps = -1; break; }
    }
    *nsteps_out = nsteps;
    return y0;
}

/* start points s0 >= 0 with A e^{a s0} + B e^{b s0} = Omega^2 (0 if already adiabatic at s = 0) */
void d3_start_points(int64_t n, const double *A, const double *B, double a, double b, double Omega,
                     double *s0)
{
    double O2 = Omega * Omega;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        if (A[i] + B[i] >= O2) { s0[i] = 0.0; continue; }
        double lo = 0.0, hi = 1.0;
        while (A[i] * exp(a * hi) + B[i] * exp(b * hi) < O2) hi *= 2.0;
        for (int it = 0; it < 200; it++) {
            double mid = 0.5 * (lo + hi);
            if (A[i] * exp(a * mid) + B[i] * exp(b * mid) < O2) lo = mid;
            else hi = mid;
            if (hi - lo < 1e-15 * fmax(1.0, hi)) break;
        }
        s0[i] = 0.5 * (lo + hi);
    }
}

/* chi(0) = phi(0) for every mode; steps[i] = accepted steps (-1 if the step limit was reached) */
void d3_batch(int64_t n, const double *s0, const double *ic0, const double *ic1, const double *A,
              const double *B, double a, double b, double rtol, double atol, const double *Am,
              const double *Bv, const double *Cv, const double *E3, const double *E5, double *out,
              int64_t *steps)
{
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
        if (s0[i] == 0.0) { out[i] = ic0[i]; steps[i] = 0; continue; }
        out[i] = integrate(s0[i], ic0[i], ic1[i], A[i], B[i], a, b, rtol, atol, Am, Bv, Cv, E3, E5,
                           &steps[i]);
    }
}
