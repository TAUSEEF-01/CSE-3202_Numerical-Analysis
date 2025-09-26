from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional
import csv
import matplotlib.pyplot as plt


def f(x: float) -> float:
    g = 9.81
    c = 15.0
    t = 10.0
    # Using math.e via exp for numerical stability
    return (g * x / c) * (1 - math.exp(-((c / x) * t))) - 36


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
    for it in range(max_iter):
        f_prev = f(x_prev)
        f_i = f(xi)
        if f_i == 0:  # exact root
            records.append(SecantIteration(it + 1, x_prev, xi, f_prev, f_i, xi, None))
            break
        denom = f_i - f_prev
        if denom == 0:
            raise ZeroDivisionError("Zero denominator encountered in secant formula.")
        xi_next = (x_prev * f_i - xi * f_prev) / denom
        if it == 0:
            ea = None
        else:
            ea = abs((xi_next - xi) / xi_next) if xi_next != 0 else abs(xi_next - xi)
        records.append(SecantIteration(it + 1, x_prev, xi, f_prev, f_i, xi_next, ea))
        if ea is not None and ea <= tol:
            break
        x_prev, xi = xi, xi_next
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
    axes[0].plot(iterations, xi_vals, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("xi")
    axes[0].set_title("Secant Method Convergence of xi")
    axes[0].grid(True, ls=":")

    if errors:
        axes[1].semilogy(error_iters, errors, marker="o", color="tab:red")
        axes[1].set_ylabel("Approx. Relative Error")
    else:
        axes[1].text(0.5, 0.5, "No error data", ha="center", va="center")
    axes[1].set_xlabel("Iteration")
    axes[1].set_title("Error Reduction (log scale)")
    axes[1].grid(True, which="both", ls=":")

    fig.suptitle("Secant Method Convergence")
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
    header = f"{'it':>3} | {'x_prev':>18} | {'xi':>18} | {'f(prev)':>18} | {'f(xi)':>18} | {'xi_next':>18} | {'ea':>18}"
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.10e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.x_prev:18.10f} | {r.xi:18.10f} | {r.f_prev:18.10e} | {r.f_i:18.10e} | {r.xi_next:18.10f} | {ea_display:>18}"
        )


def main():
    x_prev = 30
    xi = 40
    tol = 0.00001
    records = secant_method(x_prev, xi, tol=tol, max_iter=100)

    for idx, r in enumerate(records):
        err_print = (
            "N/A (first)" if r.approx_error is None else f"{r.approx_error:.10e}"
        )
        print(f"Iteration: {idx}")
        print(f"Absolute error: {err_print}")

    _print_table(records)

    out_csv = "secant_results.csv"
    out_plot = "secant_convergence.png"
    out_error_linear = "secant_error_linear.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)
    plot_error_linear(records, out_error_linear)

    final = records[-1]
    print(
        f"\nApproximate root: xi ≈ {final.xi_next:.10f}, f(xi) = {f(final.xi_next):.10e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.10e}")
    print(
        f"Results saved to {out_csv}; convergence plot: {out_plot}; error plot: {out_error_linear}"
    )


if __name__ == "__main__":
    main()
