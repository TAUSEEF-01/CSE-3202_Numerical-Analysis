from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional
import csv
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


@dataclass
class SecantIteration:
    iteration: int
    x_prev: float
    xi: float
    f_prev: float
    f_i: float
    xi_next: float
    approx_error: Optional[float]


def secant_method(
    x_prev: float,
    xi: float,
    tol: float = 0.00001,
    max_iter: int = 100,
) -> List[SecantIteration]:
    records: List[SecantIteration] = []
    x_prev = round(x_prev, 5)  # Round initial values to 5 decimal places
    xi = round(xi, 5)
    tol = round(tol, 5)  # Round tolerance to 5 decimal places

    for it in range(max_iter):
        # Round all calculations to 5 decimal places to avoid round-off errors
        x_prev = round(x_prev, 5)
        xi = round(xi, 5)

        f_prev = round(f(x_prev), 5)
        f_i = round(f(xi), 5)

        denom = round(f_i - f_prev, 5)
        if denom == 0:
            raise ZeroDivisionError("Zero denominator encountered in secant formula.")

        xi_next = round((x_prev * f_i - xi * f_prev) / denom, 5)

        if it == 0:
            ea = None
        else:
            if xi_next != 0:
                ea = round(abs((xi_next - xi) / xi_next), 5)
            else:
                ea = round(abs(xi_next - xi), 5)

        records.append(SecantIteration(it + 1, x_prev, xi, f_prev, f_i, xi_next, ea))

        f_next = round(f(xi_next), 5)
        if f_next == 0:  # exact root
            records.append(SecantIteration(it + 1, x_prev, xi, f_prev, f_i, xi_next, 0))
            break

        if ea is not None and ea <= tol:
            break

        x_prev, xi = round(xi, 5), round(xi_next, 5)

    return records


def save_results_csv(records: List[SecantIteration], filename: str) -> None:
    with open(filename, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(
            [
                "iteration",
                "x_prev",
                "xi",
                "f(x_prev)",
                "f(xi)",
                "xi_next",
                "approx_rel_error",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.iteration,
                    r.x_prev,
                    r.xi,
                    r.f_prev,
                    r.f_i,
                    r.xi_next,
                    r.approx_error if r.approx_error is not None else "",
                ]
            )


def plot_convergence(records: List[SecantIteration], filename: str) -> None:
    iterations = [r.iteration for r in records]
    xi_vals = [r.xi for r in records]
    errors = [r.approx_error for r in records if r.approx_error is not None]
    error_iters = [r.iteration for r in records if r.approx_error is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Convergence of xi
    axes[0].plot(iterations, xi_vals, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("xi estimate")
    axes[0].set_title("Secant Method Convergence of xi")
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

    fig.suptitle("Secant Method: Convergence and Error Analysis")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.close(fig)


def plot_error_linear(records: List[SecantIteration], filename: str) -> None:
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


def _print_table(records: List[SecantIteration]) -> None:
    header = f"{'it':>3} | {'x_prev':>12} | {'xi':>12} | {'f(prev)':>12} | {'f(xi)':>12} | {'xi_next':>12} | {'ea':>12}"
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.x_prev:12.6f} | {r.xi:12.6f} | {r.f_prev:12.3e} | {r.f_i:12.3e} | {r.xi_next:12.6f} | {ea_display:>12}"
        )


def main():
    x_prev = round(1.5, 5)  # Initial values with 5 decimal precision
    xi = round(2.0, 5)
    tol = round(0.00001, 5)  # Tolerance with 5 decimal precision
    records = secant_method(x_prev, xi, tol=tol, max_iter=100)

    for idx, r in enumerate(records):
        err_print = "N/A (first)" if r.approx_error is None else f"{r.approx_error}"
        print(f"Iteration: {idx}")
        print(f"Absolute error: {err_print}")

    _print_table(records)

    out_csv = "secant_results.csv"
    out_plot = "secant_convergence.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)

    final = records[-1]
    print(
        f"\nApproximate root: xi ≈ {final.xi_next:.10f}, f(xi) = {f(final.xi_next):.3e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.3e}")
    print(
        f"Results saved to {out_csv}; combined convergence and error plot: {out_plot}"
    )


if __name__ == "__main__":
    main()
