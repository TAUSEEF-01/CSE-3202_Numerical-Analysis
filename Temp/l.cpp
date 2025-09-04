#include <bits/stdc++.h>
using namespace std;

template <class F>
void bisection_no_true_root(F f, long double xl, long double xu, long double tol, int maxit) {
    cout << fixed << setprecision(10);
    cout << "k,xl,xu,xr,f(xr),Lk(approx error)\n";

    long double L0 = xu - xl;
    for (int k = 1; k <= maxit; ++k) {
        long double xr = (xl + xu) / 2.0L;
        long double fxr = f(xr);
        long double Lk = (xu - xl); // current interval length

        cout << k << "," << xl << "," << xu << "," << xr << "," << fxr << "," << Lk << "\n";

        if (fabsl(fxr) == 0.0L || Lk < tol) {
            cout << "Root approximation after " << k << " iterations: " << xr << "\n";
            cout << "Estimated absolute error <= " << Lk << "\n";
            break;
        }

        if (f(xl) * fxr < 0.0L) xu = xr;
        else xl = xr;
    }
}

long double f_problem1(long double x) {
    return 225.0L + 82.0L*x - 90.0L*x*x + 44.0L*pow(x,3) - 8.0L*pow(x,4) + 0.7L*pow(x,5);
}

int main() {
    long double xl = -1.2L, xu = -1.0L;
    long double tol = 1e-4; // required accuracy
    int maxit = 50;

    bisection_no_true_root(f_problem1, xl, xu, tol, maxit);
    return 0;
}
