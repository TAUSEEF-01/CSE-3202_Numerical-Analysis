#include <iostream>
#include <cmath>
#include <iomanip>
using namespace std;

// Function to compute factorial
double factorial(int n) {
    double fact = 1.0;
    for (int i = 1; i <= n; i++)
        fact *= i;
    return fact;
}

// Approximate e^x using n terms of Taylor series
double taylor_exp(double x, int n) {
    double sum = 0.0;
    for (int k = 0; k <= n; k++)
        sum += pow(x, k) / factorial(k);
    return sum;
}

// Calculate error using Lagrange form of remainder
double taylor_error(double x, int n) {
    double remainder = (pow(x, n + 1) / factorial(n + 1)) * exp(fabs(x));
    return remainder;
}

int main() {
    double x;
    int n;

    cout << "Enter value of x: ";
    cin >> x;
    cout << "Enter number of terms (n): ";
    cin >> n;

    double approx = taylor_exp(x, n);
    double actual = exp(x);
    double abs_error = fabs(actual - approx);
    double error_bound = taylor_error(x, n);

    cout << fixed << setprecision(10);
    cout << "\nActual value of e^x: " << actual;
    cout << "\nApproximation using " << n << " terms: " << approx;
    cout << "\nActual absolute error: " << abs_error;
    cout << "\nError bound (from Taylor's theorem): " << error_bound << endl;

    return 0;
}
