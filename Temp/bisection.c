#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <errno.h>
#include <string.h>

/*
 * Bisection Method for Root Finding
 * ---------------------------------
 * Finds a root of f(x)=0 in interval [a,b] assuming f is continuous
 * and f(a)*f(b) < 0.
 *
 * Compile (GCC / Clang):
 *   gcc bisection.c -o bisection -O2 -Wall -Wextra -pedantic -std=c11
 *
 * Usage:
 *   ./bisection a b tolerance max_iter
 * Example:
 *   ./bisection 1 2 1e-6 100
 * (Using the default function f(x) = x^3 - x - 2 whose root ≈ 1.52138)
 */

/* Function whose root we seek. Modify as needed. */
static double f(double x) {
    return x * x * x - x - 2.0; // Example: x^3 - x - 2
}

/* Safe string -> double conversion */
static int parse_double(const char *s, double *out) {
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0') return 0;
    *out = v;
    return 1;
}

/* Safe string -> int conversion */
static int parse_int(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < 1 || v > 100000000) return 0;
    *out = (int)v;
    return 1;
}

/* Bisection algorithm
 * Returns 0 on success, non-zero on failure.
 */
static int bisection(double a, double b, double tol, int max_iter, double *root, int *iterations, double *final_error, double *f_at_root) {
    double fa = f(a);
    double fb = f(b);

    if (fa == 0.0) { *root = a; *iterations = 0; *final_error = 0.0; *f_at_root = 0.0; return 0; }
    if (fb == 0.0) { *root = b; *iterations = 0; *final_error = 0.0; *f_at_root = 0.0; return 0; }

    if (fa * fb > 0.0) {
        fprintf(stderr, "Error: f(a) and f(b) must have opposite signs (f(a)=%.16g, f(b)=%.16g)\n", fa, fb);
        return 1;
    }

    double mid = a;
    double fmid = fa;
    int k;
    for (k = 1; k <= max_iter; ++k) {
        mid = 0.5 * (a + b);
        fmid = f(mid);
        double interval_width = fabs(b - a);

        if (fmid == 0.0 || interval_width < 2.0 * tol) { // interval width test ensures |mid - root| <= tol
            break;
        }

        if (fa * fmid < 0.0) {
            b = mid;
            fb = fmid;
        } else {
            a = mid;
            fa = fmid;
        }
    }

    *root = mid;
    *iterations = k;
    *final_error = fabs(b - a) * 0.5; // half interval width
    *f_at_root = fmid;

    if (k > max_iter) {
        fprintf(stderr, "Warning: Maximum iterations reached without desired tolerance.\n");
        return 2;
    }

    return 0;
}

int main(int argc, char *argv[]) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s a b tolerance max_iter\n", argv[0]);
        fprintf(stderr, "Example: %s 1 2 1e-6 100\n", argv[0]);
        return 1;
    }

    double a, b, tol; int max_iter;
    if (!parse_double(argv[1], &a)) { fprintf(stderr, "Invalid a\n" ); return 1; }
    if (!parse_double(argv[2], &b)) { fprintf(stderr, "Invalid b\n" ); return 1; }
    if (!parse_double(argv[3], &tol) || tol <= 0) { fprintf(stderr, "Invalid tolerance\n" ); return 1; }
    if (!parse_int(argv[4], &max_iter) || max_iter < 1) { fprintf(stderr, "Invalid max_iter\n" ); return 1; }

    double root, err, froot; int iterations;
    int status = bisection(a, b, tol, max_iter, &root, &iterations, &err, &froot);

    if (status == 0) {
        printf("Root ≈ %.10f\n", root);
        printf("f(root) = %.10e\n", froot);
        printf("Iterations = %d\n", iterations);
        printf("Estimated absolute error ≤ %.10e\n", err);
    } else if (status == 2) {
        printf("Approximation (max iterations) root ≈ %.10f\n", root);
        printf("f(root) = %.10e\n", froot);
        printf("Iterations = %d\n", iterations);
        printf("Final half-interval (error bound) ≈ %.10e\n", err);
    } else {
        return 1; // error already printed
    }

    return 0;
}
