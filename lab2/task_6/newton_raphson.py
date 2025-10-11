from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import csv
import math
import matplotlib.pyplot as plt


def f(x: float) -> float:
    e = 2.71828  # Using 5 decimal places for e
    # Round intermediate calculations to 5 decimal places
    x_half = round(x / 2, 5)
    exp_term = round(pow(e, -x_half), 5)
    x_cubed = round(x * x * x, 5)
    ten_x = round(10 * x, 5)
    five_exp = round(5 * exp_term, 5)

    result = round(x_cubed - ten_x + five_exp - 2, 5)
    return result


def df(x: float) -> float:
    e = 2.71828  # Using 5 decimal places for e
    # Round intermediate calculations to 5 decimal places
    x_half = round(x / 2, 5)
    exp_term = round(pow(e, -x_half), 5)
    three_x_squared = round(3 * x * x, 5)
    derivative_exp = round((5 / 2) * exp_term, 5)

    result = round(three_x_squared - 10 - derivative_exp, 5)
    return result


@dataclass
class NewtonIteration:
    iteration: int
    xi: float
    fxi: float
    dfxi: float
    xi_next: float
    approx_error: Optional[float]


def newton_raphson(
    x0: float,
    tol: float = 0.00001,
    max_iter: int = 100,
) -> List[NewtonIteration]:
    records: List[NewtonIteration] = []
    xi = round(x0, 5)  # Round initial value to 5 decimal places
    xi_prev: Optional[float] = None
    tol = round(tol, 5)  # Round tolerance to 5 decimal places

    for it in range(max_iter):
        xi = round(xi, 5)  # Ensure xi is rounded to 5 decimal places
        fxi = round(f(xi), 5)
        dfxi = round(df(xi), 5)

        if dfxi == 0:
            raise ZeroDivisionError("Derivative became zero; Newton-Raphson failed.")

        xi_next = round(xi - fxi / dfxi, 5)

        if fxi == 0:
            records.append(NewtonIteration(it + 1, xi, fxi, dfxi, xi, None))
            break

        if xi_prev is None:
            ea = None
        else:
            if xi_next != 0:
                ea = round(abs((xi_next - xi) / xi_next), 5)
            else:
                ea = round(abs(xi_next - xi), 5)

        records.append(NewtonIteration(it + 1, xi, fxi, dfxi, xi_next, ea))

        if ea is not None and ea <= tol:
            break

        xi_prev = round(xi, 5)
        xi = xi_next
    return records


def save_results_csv(records: List[NewtonIteration], filename: str) -> None:
    with open(filename, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(
            ["iteration", "xi", "f(xi)", "f'(xi)", "xi_next", "approx_rel_error"]
        )
        for r in records:
            writer.writerow(
                [
                    r.iteration,
                    r.xi,
                    r.fxi,
                    r.dfxi,
                    r.xi_next,
                    r.approx_error if r.approx_error is not None else "",
                ]
            )


def plot_convergence(records: List[NewtonIteration], filename: str) -> None:
    iterations = [r.iteration for r in records]
    xi_vals = [r.xi for r in records]
    errors = [r.approx_error for r in records if r.approx_error is not None]
    error_iters = [r.iteration for r in records if r.approx_error is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Convergence of xi
    axes[0].plot(iterations, xi_vals, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("xi estimate")
    axes[0].set_title("Newton-Raphson Convergence of xi")
    axes[0].grid(True, ls=":")

    # Error plot (linear scale)
    if errors:
        axes[1].plot(error_iters, errors, marker="o", color="tab:red")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Approx. Relative Error")
        axes[1].set_title("Error vs Iteration (Linear Scale)")
        axes[1].grid(True, ls=":")
    else:
        axes[1].text(
            0.5, 0.5, "No error data (only 1 iteration)", ha="center", va="center"
        )
        axes[1].set_xlabel("Iteration")
        axes[1].set_title("Error vs Iteration (Linear Scale)")

    fig.suptitle("Newton-Raphson Method: Convergence and Error Analysis")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.close(fig)


def plot_error_linear(records: List[NewtonIteration], filename: str) -> None:
    error_iters = [r.iteration for r in records if r.approx_error is not None]
    errors = [r.approx_error for r in records if r.approx_error is not None]
    if not errors:
        return
    plt.figure(figsize=(6, 4))
    plt.plot(error_iters, errors, marker="o")
    plt.xlabel("Iteration")
    plt.ylabel("Approx. Relative Error")
    plt.title("Error vs Iteration (Linear Scale)")
    plt.grid(True, ls=":")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def _print_table(records: List[NewtonIteration]) -> None:
    header = f"{'it':>3} | {'xi':>12} | {'f(xi)':>12} | {'f\'(xi)':>12} | {'xi_next':>12} | {'ea':>12}"
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xi:12.6f} | {r.fxi:12.3e} | {r.dfxi:12.3e} | {r.xi_next:12.6f} | {ea_display:>12}"
        )


def main():
    xi0 = round(1.5, 5)  # Initial guess with 5 decimal precision
    tol = round(0.00001, 5)  # Tolerance with 5 decimal precision
    records = newton_raphson(xi0, tol=tol, max_iter=100)

    # Print C++ style progress mimic
    for idx, r in enumerate(records):
        if r.approx_error is None:
            err_print = "N/A (first)"
        else:
            err_print = f"{r.approx_error}"
        print(f"Iteration: {idx}")
        print(f"Absolute error: {err_print}")

    _print_table(records)

    out_csv = "newton_raphson_results.csv"
    out_plot = "newton_raphson_convergence.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)

    final = records[-1]
    print(
        f"\nApproximate root: xi = {final.xi_next:.10f}, f(xi) = {f(final.xi_next):.3e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.3e}")
    print(
        f"Results saved to {out_csv}; combined convergence and error plot: {out_plot}"
    )


if __name__ == "__main__":
    main()
