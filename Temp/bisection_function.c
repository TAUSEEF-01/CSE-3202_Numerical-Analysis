#include <stdio.h>
#include <math.h>

/* Generic function pointer type for f(x) */
typedef double (*Func)(double);

/* Example function: change or add more as needed */
static double sample_function(double x) {
    return x * x * x - x - 2.0; // Root near 1.52138
}

/* Bisection method
 * Inputs: f, interval [a,b], tolerance tol (>0), max_iter (>0)
 * Outputs (by pointer): *root (approx root), returns 0 on success, 1 on invalid interval, 2 on max_iter reached
 */
int bisection(Func f, double a, double b, double tol, int max_iter, double *root) {
    double fa = f(a);
    double fb = f(b);
    if (fa == 0.0) { *root = a; return 0; }
    if (fb == 0.0) { *root = b; return 0; }
    if (fa * fb > 0.0) return 1; // no sign change

    for (int k = 0; k < max_iter; ++k) {
        double mid = 0.5 * (a + b);
        double fmid = f(mid);
        if (fmid == 0.0 || fabs(b - a) * 0.5 < tol) { *root = mid; return 0; }
        if (fa * fmid < 0.0) { b = mid; fb = fmid; } else { a = mid; fa = fmid; }
    }
    *root = 0.5 * (a + b);
    return 2; // max iterations used
}

int main(void) {
    double a, b, tol; int max_iter;
    printf("Enter a b tol max_iter: ");
    if (scanf("%lf %lf %lf %d", &a, &b, &tol, &max_iter) != 4 || tol <= 0 || max_iter < 1) {
        printf("Invalid input.\n");
        return 1;
    }

    double root; int status = bisection(sample_function, a, b, tol, max_iter, &root);
    if (status == 0) {
        printf("Root approx = %.10f\n", root);
        printf("f(root) = %.10e\n", sample_function(root));
    } else if (status == 1) {
        printf("Error: f(a) and f(b) must have opposite signs.\n");
    } else {
        printf("Max iterations reached. Last approx = %.10f (f=%.3e)\n", root, sample_function(root));
    }
    return 0;
}
