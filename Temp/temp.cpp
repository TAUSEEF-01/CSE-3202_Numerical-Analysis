#include <bits/stdc++.h>
using namespace std;

struct IterRow {
    int k;
    long double xl, xu, xr, fxr;
    long double ea_pct; // approximate relative error (%)
    long double et_pct; // true relative error (%), needs true root
    long double abs_err; // |true - xr|
};

struct RunResult {
    long double root;
    vector<IterRow> rows;
};

template <class F>
long double bisection_once(F f, long double &xl, long double &xu) {
    long double xr = (xl + xu) / 2.0L;
    long double fxr = f(xr);
    long double fxl = f(xl);
    if (fxl * fxr < 0.0L) {
        xu = xr;
    } else {
        xl = xr;
    }
    return xr;
}

template <class F>
long double high_precision_root(F f, long double xl, long double xu, int maxit = 200) {
    // Drive the interval down very small to approximate the "true" root
    for (int i = 0; i < maxit; ++i) {
        long double xr = (xl + xu) / 2.0L;
        long double fxr = f(xr);
        long double fxl = f(xl);
        if (fabsl(fxr) == 0.0L) return xr;
        if (fxl * fxr < 0.0L) xu = xr; else xl = xr;
        if (fabsl(xu - xl) < 1e-20L) return xr;
    }
    return (xl + xu) / 2.0L;
}

template <class F>
RunResult bisection_log(
    F f,
    long double xl0,
    long double xu0,
    long double stop_ea_pct,   // stop when approximate relative error (%) < this
    int maxit,
    long double true_root      // pass NAN if unknown; we’ll skip true-error columns then
) {
    vector<IterRow> rows;
    rows.reserve(maxit + 2);

    long double xl = xl0, xu = xu0;
    long double xr_prev = numeric_limits<long double>::quiet_NaN();

    // First midpoint (k = 1)
    long double xr = (xl + xu) / 2.0L;
    long double fxr = f(xr);
    long double ea_pct = numeric_limits<long double>::quiet_NaN();
    long double et_pct = numeric_limits<long double>::quiet_NaN();
    long double abs_err = numeric_limits<long double>::quiet_NaN();

    if (!std::isnan(true_root)) {
        abs_err = fabsl(true_root - xr);
        et_pct  = fabsl((true_root - xr) / true_root) * 100.0L;
    }

    rows.push_back({1, xl, xu, xr, fxr, ea_pct, et_pct, abs_err});

    // Update bracket like bisection
    long double fxl = f(xl);
    if (fxl * fxr < 0.0L) xu = xr; else xl = xr;
    xr_prev = xr;

    for (int k = 2; k <= maxit; ++k) {
        xr = (xl + xu) / 2.0L;
        fxr = f(xr);

        // approximate relative error ea = |(xr - xr_prev)/xr| * 100%
        if (xr != 0.0L) ea_pct = fabsl((xr - xr_prev) / xr) * 100.0L;
        else ea_pct = 0.0L;

        // true error columns (if we have true root)
        if (!std::isnan(true_root)) {
            abs_err = fabsl(true_root - xr);
            if (true_root != 0.0L)
                et_pct = fabsl((true_root - xr) / true_root) * 100.0L;
            else
                et_pct = numeric_limits<long double>::quiet_NaN();
        } else {
            abs_err = et_pct = numeric_limits<long double>::quiet_NaN();
        }

        rows.push_back({k, xl, xu, xr, fxr, ea_pct, et_pct, abs_err});

        // stopping tests
        if (fabsl(fxr) == 0.0L) break;
        if (!std::isnan(ea_pct) && ea_pct < stop_ea_pct) break;

        // bisection bracket update
        fxl = f(xl);
        if (fxl * fxr < 0.0L) xu = xr; else xl = xr;
        xr_prev = xr;
    }

    return {xr, rows};
}

void write_csv(const string &path, const vector<IterRow> &rows) {
    ofstream out(path);
    out.setf(std::ios::fixed); out << setprecision(10);
    out << "k,xl,xu,xr,f(xr),ea_percent,et_percent,abs_error\n";
    for (const auto &r : rows) {
        auto print_or_nan = [&](long double v){
            if (std::isnan((double)v)) out << "nan";
            else out << v;
        };
        out << r.k << ','
            << r.xl << ','
            << r.xu << ','
            << r.xr << ','
            << r.fxr << ',';
        print_or_nan(r.ea_pct); out << ',';
        print_or_nan(r.et_pct); out << ',';
        print_or_nan(r.abs_err); out << '\n';
    }
}

// ------------------------- Problem 1 -------------------------
// f(x) = 225 + 82x − 90x^2 + 44x^3 − 8x^4 + 0.7x^5
long double f_problem1(long double x) {
    return 225.0L + 82.0L*x - 90.0L*x*x + 44.0L*powl(x,3) - 8.0L*powl(x,4) + 0.7L*powl(x,5);
}

// ------------------------- Problem 2 -------------------------
// f(y) = 1 - Q^2 / ( g * A_c(y)^3 * B(y) )
// with B(y) = 3 + y, A_c(y) = 3y + y^2/2
struct ChannelParams { long double Q, g; };
long double f_problem2(long double y, const ChannelParams &P) {
    long double B = 3.0L + y;
    long double Ac = 3.0L*y + 0.5L*y*y;
    long double denom = P.g * powl(Ac, 3) * B;
    return 1.0L - (P.Q*P.Q) / denom;
}

int main() {
    cout.setf(std::ios::fixed);
    cout << setprecision(10);

    // ---------------- Run Problem 1 ----------------
    {
        long double xl = -1.2L, xu = -1.0L;
        auto f1 = [](long double x){ return f_problem1(x); };

        // Check sign change
        if (f1(xl) * f1(xu) > 0.0L) {
            cerr << "[Problem 1] f(xl)*f(xu) > 0. No guaranteed root in the bracket.\n";
        } else {
            // Get high-precision "true" root inside the given bracket
            long double x_true = high_precision_root(f1, xl, xu, 300);

            // Now do the logged run with requested stopping rule:
            // PDF: iterate until approx error < 0.05%
            long double stop_ea_pct = 0.05L; // %
            int maxit = 200;

            RunResult R = bisection_log(f1, -1.2L, -1.0L, stop_ea_pct, maxit, x_true);

            cout << "Problem 1 estimated root: " << R.root << "\n";
            cout << "Writing Problem 1 iterations to problem1_iterations.csv\n";
            write_csv("problem1_iterations.csv", R.rows);

            // Also write a simple (iter, |true error|) CSV for plotting
            ofstream e1("problem1_abs_error_vs_iter.csv");
            e1.setf(std::ios::fixed); e1 << setprecision(10);
            e1 << "k,abs_error\n";
            for (auto &r : R.rows) {
                if (!std::isnan((double)r.abs_err))
                    e1 << r.k << "," << r.abs_err << "\n";
            }
        }
    }

    // ---------------- Run Problem 2 ----------------
    {
        ChannelParams P{20.0L, 9.81L};
        auto f2 = [&](long double y){ return f_problem2(y, P); };

        long double xl = 0.5L, xu = 2.5L;
        if (f2(xl) * f2(xu) > 0.0L) {
            cerr << "[Problem 2] f(xl)*f(xu) > 0. No guaranteed root in the bracket.\n";
        } else {
            // "True" root by high-precision bisection within the bracket
            long double y_true = high_precision_root(f2, xl, xu, 300);

            // Stop when approx error < 1% OR iteration > 10
            long double stop_ea_pct = 1.0L; // %
            int maxit = 10;

            RunResult R = bisection_log(f2, 0.5L, 2.5L, stop_ea_pct, maxit, y_true);

            cout << "Problem 2 estimated critical depth y: " << R.root << "\n";
            cout << "Writing Problem 2 iterations to problem2_iterations.csv\n";
            write_csv("problem2_iterations.csv", R.rows);

            ofstream e2("problem2_abs_error_vs_iter.csv");
            e2.setf(std::ios::fixed); e2 << setprecision(10);
            e2 << "k,abs_error\n";
            for (auto &r : R.rows) {
                if (!std::isnan((double)r.abs_err))
                    e2 << r.k << "," << r.abs_err << "\n";
            }
        }
    }

    // Notes printed for the user
    cout << "\nCSV files generated:\n"
            "  - problem1_iterations.csv\n"
            "  - problem1_abs_error_vs_iter.csv\n"
            "  - problem2_iterations.csv\n"
            "  - problem2_abs_error_vs_iter.csv\n";
    cout << "Columns: k, xl, xu, xr, f(xr), ea(%), et(%), |true error|.\n";
    cout << "Precision: 10 decimal places.\n";
    return 0;
}
