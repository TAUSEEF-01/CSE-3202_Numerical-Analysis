












// #include <iostream>
// #include <fstream>
// #include <iomanip>
// #include <vector>
// #include <cmath>

// double f(double x)
// {
//     return 225.0 + 82.0 * x - 90.0 * pow(x, 2) + 44.0 * pow(x, 3) - 8.0 * pow(x, 4) + 0.7 * pow(x, 5);
// }

// int main()
// {
//     double xl = -1.2, xu = -1.0;
//     double xr, xr_prev;
//     double es = 100.0, et, ea;
//     int iter = 0;
//     const double es_stop = 0.0005; // 0.05%
//     std::vector<double> abs_errors;

//     double xl0 = xl, xu0 = xu; // Save initial bounds

//     std::ofstream fout("output.txt");
//     fout << std::fixed << std::setprecision(10);
//     fout << "Iter\t xl\t\t xu\t\t xr\t\t f(xr)\t\t TrueError(%)\t AbsError\t ApproxRelError(%)\n";

//     xr_prev = xl;

//     while (es > es_stop)
//     {
//         xr = (xl + xu) / 2.0;
//         double fxr = f(xr);

//         // Absolute error: half the current interval
//         ea = (xu - xl) / 2.0;

//         // True error: relative to initial interval length
//         et = ea / (xu0 - xl0) * 100.0;

//         // Approximate relative error
//         if (iter > 0)
//         {
//             es = std::abs((xr - xr_prev) / xr) * 100.0;
//         }
//         else
//         {
//             es = 100.0;
//         }

//         fout << iter + 1 << "\t"
//              << xl << "\t"
//              << xu << "\t"
//              << xr << "\t"
//              << fxr << "\t"
//              << et << "\t"
//              << ea << "\t"
//              << es << "\n";

//         abs_errors.push_back(ea);

//         // Bisection logic
//         if (f(xl) * fxr < 0)
//             xu = xr;
//         else
//             xl = xr;

//         xr_prev = xr;
//         iter++;
//     }

//     fout << "\nAbsolute Error vs Iteration:\n";
//     for (size_t i = 0; i < abs_errors.size(); ++i)
//     {
//         fout << "Iter " << (i + 1) << ": " << abs_errors[i] << "\n";
//     }

//     fout.close();

//     // For graph, output data to a CSV for external plotting
//     std::ofstream ferr("error_vs_iter.csv");
//     ferr << "Iteration,AbsoluteError\n";
//     for (size_t i = 0; i < abs_errors.size(); ++i)
//     {
//         ferr << (i + 1) << "," << abs_errors[i] << "\n";
//     }
//     ferr.close();

//     std::cout << "Results written to output.txt and error_vs_iter.csv\n";
//     return 0;
// }
