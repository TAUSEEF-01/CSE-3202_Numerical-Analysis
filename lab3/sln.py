import numpy as np
import matplotlib.pyplot as plt


def swap_rows_for_diagonal(A, b):
    A_copy = A.copy()
    b_copy = b.copy()
    n = len(b)

    for i in range(n):
        if A_copy[i, i] == 0:

            swap_row = -1
            for k in range(i + 1, n):
                if A_copy[k, i] != 0:
                    swap_row = k
                    break

            if swap_row != -1:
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
    with open("input2.txt", "r") as f:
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
