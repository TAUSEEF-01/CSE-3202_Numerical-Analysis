vector<double> jacobi(const vector<vector<double>>& A, const vector<double>& b,
//                       vector<double> x0, double tol, int max_iter) {
//     int n = b.size();
//     vector<double> x_new(n);

//     for (int k = 1; k <= max_iter; k++) {
//         for (int i = 0; i < n; i++) {
//             if (A[i][i] == 0) {
//                 cerr << "Zero found on diagonal element.\n";
//                 exit(1);
//             }
//             double s = 0;
//             for (int j = 0; j < n; j++)
//                 if (j != i) s += A[i][j] * x0[j];
//             x_new[i] = (b[i] - s) / A[i][i];
//         }

//         double err = 0, res = 0;
//         for (int i = 0; i < n; i++) {
//             err = max(err, fabs(x_new[i] - x0[i]));
//             double sum = 0;
//             for (int j = 0; j < n; j++) sum += A[i][j] * x_new[j];
//             res += pow(sum - b[i], 2);
//         }
//         res = sqrt(res);
//         cout << "Iteration " << k << ": ";
//         for (double xi : x_new) cout << fixed << setprecision(6) << xi << " ";
//         cout << " Error = " << err << " Residual = " << res << endl;

//         if (err < tol) return x_new;
//         x0 = x_new;
//     }
//     cout << "Jacobi did not converge within max iterations.\n";
//     return x_new;
// }
