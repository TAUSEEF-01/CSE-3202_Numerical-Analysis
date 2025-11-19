# from __future__ import annotations

# import math
# import numpy as np
# import matplotlib.pyplot as plt
# import csv
# from dataclasses import dataclass
# from typing import List, Tuple, Optional


# @dataclass
# class IterationData:
#     iteration: int
#     x_values: List[float]
#     error: float
#     residual: float


# def jacobi(
#     A: List[List[float]], b: List[float], x0: List[float], tol: float, max_iter: int
# ) -> Tuple[List[float], List[IterationData]]:
#     """Jacobi iterative method for solving linear equations Ax = b"""
#     n = len(b)
#     x_new = [0.0] * n
#     records = []

#     for k in range(1, max_iter + 1):
#         for i in range(n):
#             if A[i][i] == 0:
#                 print("Zero found on diagonal element.")
#                 exit(1)

#             s = 0.0
#             for j in range(n):
#                 if j != i:
#                     s += A[i][j] * x0[j]
#             x_new[i] = (b[i] - s) / A[i][i]

#         # Calculate error and residual
#         err = 0.0
#         res = 0.0

#         for i in range(n):
#             err = max(err, abs(x_new[i] - x0[i]))
#             sum_val = 0.0
#             for j in range(n):
#                 sum_val += A[i][j] * x_new[j]
#             res += (sum_val - b[i]) ** 2

#         res = math.sqrt(res)

#         print(f"Iteration {k}: ", end="")
#         for xi in x_new:
#             print(f"{xi:.6f} ", end="")
#         print(f" Error = {err:.6f} Residual = {res:.6f}")

#         # Store iteration data
#         records.append(IterationData(k, x_new.copy(), err, res))

#         if err < tol:
#             return x_new, records

#         x0 = x_new.copy()

#     print("Jacobi did not converge within max iterations.")
#     return x_new, records


# def gauss_seidel(
#     A: List[List[float]], b: List[float], x0: List[float], tol: float, max_iter: int
# ) -> Tuple[List[float], List[IterationData]]:
#     """Gauss-Seidel iterative method for solving linear equations Ax = b"""
#     n = len(b)
#     records = []

#     for k in range(1, max_iter + 1):
#         x_old = x0.copy()

#         for i in range(n):
#             if A[i][i] == 0:
#                 print("Zero found on diagonal element.")
#                 exit(1)

#             s1 = 0.0
#             s2 = 0.0

#             for j in range(i):
#                 s1 += A[i][j] * x0[j]

#             for j in range(i + 1, n):
#                 s2 += A[i][j] * x_old[j]

#             x0[i] = (b[i] - s1 - s2) / A[i][i]

#         # Calculate error and residual
#         err = 0.0
#         res = 0.0

#         for i in range(n):
#             err = max(err, abs(x0[i] - x_old[i]))
#             sum_val = 0.0
#             for j in range(n):
#                 sum_val += A[i][j] * x0[j]
#             res += (sum_val - b[i]) ** 2

#         res = math.sqrt(res)

#         print(f"Iteration {k}: ", end="")
#         for xi in x0:
#             print(f"{xi:.6f} ", end="")
#         print(f" Error = {err:.6f} Residual = {res:.6f}")

#         # Store iteration data
#         records.append(IterationData(k, x0.copy(), err, res))

#         if err < tol:
#             return x0, records

#     print("Gauss-Seidel did not converge within max iterations.")
#     return x0, records


# def save_results_csv(
#     records: List[IterationData], filename: str, method_name: str
# ) -> None:
#     """Save iteration results to CSV file"""
#     with open(filename, "w", newline="", encoding="utf-8") as fcsv:
#         writer = csv.writer(fcsv)

#         # Create header based on number of variables
#         if records:
#             n_vars = len(records[0].x_values)
#             header = (
#                 ["iteration"]
#                 + [f"x{i+1}" for i in range(n_vars)]
#                 + ["error", "residual"]
#             )
#             writer.writerow(header)

#             for r in records:
#                 row = [r.iteration] + r.x_values + [r.error, r.residual]
#                 writer.writerow(row)


# def plot_residual_convergence(
#     jacobi_records: List[IterationData], gs_records: List[IterationData], filename: str
# ) -> None:
#     """Plot residual convergence for both methods"""
#     jacobi_iterations = [r.iteration for r in jacobi_records]
#     jacobi_residuals = [r.residual for r in jacobi_records]

#     gs_iterations = [r.iteration for r in gs_records]
#     gs_residuals = [r.residual for r in gs_records]

#     plt.figure(figsize=(12, 8))

#     # Plot with smaller markers and thicker lines for better visibility
#     plt.plot(
#         jacobi_iterations,
#         jacobi_residuals,
#         marker="o",
#         markersize=6,
#         label="Jacobi Method",
#         linewidth=2.5,
#         color="red",
#         markerfacecolor="darkred",
#         markeredgecolor="darkred",
#     )
#     plt.plot(
#         gs_iterations,
#         gs_residuals,
#         marker="s",
#         markersize=6,
#         label="Gauss-Seidel Method",
#         linewidth=2.5,
#         color="blue",
#         markerfacecolor="darkblue",
#         markeredgecolor="darkblue",
#     )

#     plt.xlabel("Iteration", fontsize=12, fontweight="bold")
#     plt.ylabel("Residual", fontsize=12, fontweight="bold")
#     plt.title(
#         "Residual Convergence Comparison\n(Exponential Decay Pattern)",
#         fontsize=14,
#         fontweight="bold",
#     )

#     # Enhanced legend
#     plt.legend(loc="upper right", fontsize=11, framealpha=0.9)

#     # Enhanced grid
#     plt.grid(True, alpha=0.4, linestyle="-", linewidth=0.5)
#     plt.grid(True, alpha=0.2, linestyle="--", linewidth=0.3, which="minor")

#     # Use log scale for better visualization of exponential decay
#     plt.yscale("log")

#     # Set more detailed y-axis ticks for better curve visualization
#     if jacobi_residuals or gs_residuals:
#         all_residuals = jacobi_residuals + gs_residuals
#         min_residual = min(all_residuals)
#         max_residual = max(all_residuals)

#         # Create more y-axis tick points for smoother curve appearance
#         log_min = math.log10(min_residual)
#         log_max = math.log10(max_residual)

#         # Generate y-ticks at multiple powers of 10 and intermediate values
#         y_ticks = []
#         for i in range(int(log_min) - 1, int(log_max) + 2):
#             for multiplier in [1, 2, 5]:
#                 tick_val = multiplier * (10**i)
#                 if min_residual * 0.1 <= tick_val <= max_residual * 10:
#                     y_ticks.append(tick_val)

#         plt.yticks(y_ticks)

#     # Set x-axis ticks for all iterations
#     max_iter = max(
#         max(jacobi_iterations) if jacobi_iterations else 0,
#         max(gs_iterations) if gs_iterations else 0,
#     )
#     plt.xticks(range(1, max_iter + 1))

#     # Add annotations for final values with better positioning
#     if jacobi_residuals:
#         plt.annotate(
#             f"Final Jacobi: {jacobi_residuals[-1]:.2e}",
#             xy=(jacobi_iterations[-1], jacobi_residuals[-1]),
#             xytext=(20, 20),
#             textcoords="offset points",
#             bbox=dict(
#                 boxstyle="round,pad=0.5", fc="yellow", alpha=0.8, edgecolor="orange"
#             ),
#             arrowprops=dict(
#                 arrowstyle="->", connectionstyle="arc3,rad=0.1", color="red"
#             ),
#             fontsize=10,
#             fontweight="bold",
#         )

#     if gs_residuals:
#         plt.annotate(
#             f"Final Gauss-Seidel: {gs_residuals[-1]:.2e}",
#             xy=(gs_iterations[-1], gs_residuals[-1]),
#             xytext=(20, -30),
#             textcoords="offset points",
#             bbox=dict(
#                 boxstyle="round,pad=0.5", fc="lightblue", alpha=0.8, edgecolor="blue"
#             ),
#             arrowprops=dict(
#                 arrowstyle="->", connectionstyle="arc3,rad=-0.1", color="blue"
#             ),
#             fontsize=10,
#             fontweight="bold",
#         )

#     # Add text showing convergence pattern
#     plt.text(
#         0.02,
#         0.98,
#         "Exponential Decay Pattern:\nResidual ∝ 1/eᵏˣ",
#         transform=plt.gca().transAxes,
#         fontsize=10,
#         verticalalignment="top",
#         horizontalalignment="left",
#         bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.7),
#     )

#     plt.tight_layout()
#     plt.savefig(filename, dpi=200, bbox_inches="tight")
#     plt.close()


# def main():
#     n = int(input())

#     A = []
#     for i in range(n):
#         while True:
#             try:
#                 temp = list(map(float, input().split()))
#                 if len(temp) != n:
#                     print(f"Error: Expected {n} values, got {len(temp)}. Try again.")
#                     continue

#                 if temp[i] == 0:
#                     print("Zero found on diagonal element.")
#                     print("Give proper input.")
#                     print("Give the row input again.")
#                     continue
#                 else:
#                     A.append(temp)
#                     break
#             except ValueError:
#                 print("Invalid input. Please enter numeric values.")

#     print("\nMatrix A: ")
#     for i in range(n):
#         for j in range(n):
#             if j == n - 1:
#                 print(f"{int(A[i][j]) if A[i][j] == int(A[i][j]) else A[i][j]}")
#             else:
#                 print(
#                     f"{int(A[i][j]) if A[i][j] == int(A[i][j]) else A[i][j]}", end=" "
#                 )

#     b = list(map(float, input().split()))

#     x0 = list(map(float, input().split()))

#     max_iter = int(input())

#     tol = float(input())

#     print("\n--- Jacobi Method ---")
#     x_jacobi, jacobi_records = jacobi(A, b, x0.copy(), tol, max_iter)

#     print("\n--- Gauss-Seidel Method ---")
#     x_gs, gs_records = gauss_seidel(A, b, x0.copy(), tol, max_iter)

#     print("\nComparison:\nJacobi and Gauss-Seidel solutions:")
#     for i in range(n):
#         print(f"x[{i+1}] = {x_jacobi[i]:.6f} (Jacobi), {x_gs[i]:.6f} (Gauss-Seidel)")

#     # Save results to CSV files
#     save_results_csv(jacobi_records, "jacobi_results.csv", "Jacobi")
#     save_results_csv(gs_records, "gauss_seidel_results.csv", "Gauss-Seidel")

#     # Plot residual convergence comparison
#     plot_residual_convergence(
#         jacobi_records, gs_records, "residual_convergence_comparison.png"
#     )

#     print(f"\nResults saved to:")
#     print(f"- jacobi_results.csv")
#     print(f"- gauss_seidel_results.csv")
#     print(f"- residual_convergence_comparison.png")


# if __name__ == "__main__":
#     main()



import numpy as np
import matplotlib.pyplot as plt


def swap_rows_for_diagonal(A, b):
    """
    Swap rows to ensure non-zero diagonal elements where possible.
    Returns the modified matrix A and vector b.
    """
    A_copy = A.copy()
    b_copy = b.copy()
    n = len(b)

    for i in range(n):
        if A_copy[i, i] == 0:
            # Find a row below current row with non-zero element in column i
            swap_row = -1
            for k in range(i + 1, n):
                if A_copy[k, i] != 0:
                    swap_row = k
                    break

            if swap_row != -1:
                # Swap rows i and swap_row
                A_copy[[i, swap_row]] = A_copy[[swap_row, i]]
                b_copy[[i, swap_row]] = b_copy[[swap_row, i]]
                print(
                    f"Swapped row {i+1} with row {swap_row+1} to avoid zero diagonal element."
                )
            else:
                print(
                    f"Warning: Could not find suitable row to swap for diagonal element A[{i+1},{i+1}]"
                )

    return A_copy, b_copy


def jacobi(A, b, x0, tol, max_iter):
    # Perform row swapping if needed to avoid zero diagonal elements
    A_modified, b_modified = swap_rows_for_diagonal(A, b)

    n = len(b_modified)
    x = x0.copy()
    residuals = []

    for k in range(1, max_iter + 1):
        x_new = np.zeros_like(x)
        for i in range(n):
            if A_modified[i, i] == 0:
                raise ValueError(
                    f"Zero found on diagonal element A[{i+1},{i+1}] even after row swapping."
                )
            s = sum(A_modified[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b_modified[i] - s) / A_modified[i, i]

        err = np.max(np.abs(x_new - x))
        res = np.sqrt(np.sum((A_modified @ x_new - b_modified) ** 2))
        residuals.append(res)

        print(
            f"Iteration {k}: {' '.join(f'{val:.6f}' for val in x_new)}  Error = {err:.6f}  Residual = {res:.6f}"
        )

        if err < tol:
            return x_new, residuals
        x = x_new.copy()

    print("Jacobi did not converge within max iterations.")
    return x, residuals


def gauss_seidel(A, b, x0, tol, max_iter):
    # Perform row swapping if needed to avoid zero diagonal elements
    A_modified, b_modified = swap_rows_for_diagonal(A, b)

    n = len(b_modified)
    x = x0.copy()
    residuals = []

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            if A_modified[i, i] == 0:
                raise ValueError(
                    f"Zero found on diagonal element A[{i+1},{i+1}] even after row swapping."
                )
            s1 = sum(A_modified[i, j] * x[j] for j in range(i))
            s2 = sum(A_modified[i, j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b_modified[i] - s1 - s2) / A_modified[i, i]

        err = np.max(np.abs(x - x_old))
        res = np.sqrt(np.sum((A_modified @ x - b_modified) ** 2))
        residuals.append(res)

        print(
            f"Iteration {k}: {' '.join(f'{val:.6f}' for val in x)}  Error = {err:.6f}  Residual = {res:.6f}"
        )

        if err < tol:
            return x, residuals

    print("Gauss-Seidel did not converge within max iterations.")
    return x, residuals


if __name__ == "__main__":
    with open("input.txt", "r") as f:
        n = int(f.readline())
        A = np.array([list(map(float, f.readline().split())) for _ in range(n)])
        b = np.array(list(map(float, f.readline().split())))
        x0 = np.array(list(map(float, f.readline().split())))
        max_iter = int(f.readline())
        tol = float(f.readline())

    print("\nMatrix A:\n", A)
    print("Vector b:", b)
    print("Initial guess x0:", x0)

    print("\n--- Jacobi Method ---")
    x_jacobi, res_jacobi = jacobi(A, b, x0, tol, max_iter)

    print("\n--- Gauss-Seidel Method ---")
    x_gs, res_gs = gauss_seidel(A, b, x0, tol, max_iter)

    print("\nComparison:")
    for i, (xj, xg) in enumerate(zip(x_jacobi, x_gs), start=1):
        print(f"x[{i}] = {xj:.6f} (Jacobi), {xg:.6f} (Gauss-Seidel)")

    # Plot residual graph
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(res_jacobi) + 1), res_jacobi, "o-", label="Jacobi Residual")
    plt.plot(range(1, len(res_gs) + 1), res_gs, "s-", label="Gauss-Seidel Residual")
    plt.xlabel("Iteration")
    plt.ylabel("Residual (Euclidean norm)")
    plt.title("Convergence of Jacobi and Gauss-Seidel Methods")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
