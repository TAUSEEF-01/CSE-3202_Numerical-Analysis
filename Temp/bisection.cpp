#include <iostream>
#include <cmath>
#include <iomanip>
using namespace std;

// Example function: f(x) = x^3 - x - 2
double f(double x) {
    return x * x * x - x - 2;
}

// Bisection (binary search style)
double bisection(double left, double right, double tol) {
    while ((right - left) >= tol) {
        // Find midpoint (just like binary search)
        double mid = (left + right) / 2.0;
        double fmid = f(mid);

        cout << "Left = " << setw(10) << left 
             << ", Right = " << setw(10) << right
             << ", Mid = " << setw(10) << mid 
             << ", f(Mid) = " << setw(12) << fmid << endl;

        // Check if root is found
        if (fabs(fmid) < tol)
            return mid;

        // Narrow the search space (binary search logic)
        if (f(left) * fmid < 0)
            right = mid;
        else
            left = mid;
    }
    return (left + right) / 2.0; // Best approximation
}

int main() {
    double left = 1, right = 2;  // Interval where root lies
    double tol = 1e-6;           // Precision

    // Check if interval is valid
    if (f(left) * f(right) > 0) {
        cerr << "Error: f(left) and f(right) must have opposite signs!" << endl;
        return 1;
    }

    double root = bisection(left, right, tol);

    cout << "\nRoot found at x ≈ " << root << endl;
    cout << "f(root) = " << f(root) << endl;
    return 0;
}
