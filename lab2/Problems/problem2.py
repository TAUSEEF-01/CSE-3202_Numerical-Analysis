"""Newton-Raphson Method implementation (converted from provided C++ logic).

Original C++ logic snippet:
    double fnc1(double x){ return x^3 + 3x^2 - 2x - 1; }
    double fnc2(double x){ return 3x^2 + 6x - 2; }
    xi_{k+1} = xi - f(xi)/f'(xi)

We reproduce that loop:
 - Initial guess xi = -0.5
 - Tolerance et = 1e-6 on approximate relative error ea = |(xi_{k+1} - xi_k)/xi_{k+1}| after first iteration
 - Stop if f(xi)=0 or ea <= tol

Added features beyond C++ code:
 - Iteration data structure capturing xi, f(xi), f'(xi), next xi, and error
 - CSV export (newton_raphson_results.csv)
 - Plots:
     * newton_raphson_convergence.png : xi vs iteration + log-scale error subplot
     * newton_raphson_error_linear.png : ea vs iteration (linear scale)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import csv
import math
import matplotlib.pyplot as plt


def f(x: float) -> float:
    g = 9.81
    c = 15.0
    t = 10.0
    # Using math.e via exp for numerical stability
    return (g * x / c) * (1 - math.exp(-((c / x) * t))) - 36


def df(x: float) -> float:
    g = 9.81
    c = 15.0
    t = 10.0
    e = 2.718281828459045
    # exp_term = math.exp(-(c * t) / x)
    # return (g / c) * (1 - exp_term - (c * t / x) * exp_term)
    # return (g/c) * (1 - math.exp(-(c/x) * t)) - (g*t/x) * math.exp(-(c/x) * t)
    return (g / c) * (1 - pow(e, (-c / x) * t)) - (g * t / x) * pow(e, -(c / x) * t)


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
    xi = x0
    xi_prev: Optional[float] = None
    for it in range(max_iter):
        fxi = f(xi)
        dfxi = df(xi)
        if dfxi == 0:
            raise ZeroDivisionError("Derivative became zero; Newton-Raphson failed.")
        xi_next = xi - fxi / dfxi
        if fxi == 0:
            records.append(NewtonIteration(it + 1, xi, fxi, dfxi, xi, None))
            break
        if xi_prev is None:
            ea = None
        else:
            ea = abs((xi_next - xi) / xi_next) if xi_next != 0 else abs(xi_next - xi)
        records.append(NewtonIteration(it + 1, xi, fxi, dfxi, xi_next, ea))
        if ea is not None and ea <= tol:
            break
        xi_prev = xi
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
    axes[0].plot(iterations, xi_vals, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("xi")
    axes[0].set_title("Newton-Raphson Convergence of xi")
    axes[0].grid(True, ls=":")

    if errors:
        axes[1].semilogy(error_iters, errors, marker="o", color="tab:red")
        axes[1].set_ylabel("Approx. Relative Error")
    else:
        axes[1].text(0.5, 0.5, "No error data", ha="center", va="center")
    axes[1].set_xlabel("Iteration")
    axes[1].set_title("Error Reduction (log scale)")
    axes[1].grid(True, which="both", ls=":")

    fig.suptitle("Newton-Raphson Method Convergence")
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
    # Use format method to avoid nested quote confusion in f-string for f'(xi)
    header = (
        "{it:>3} | {xi:>18} | {fxi:>18} | {dfxi:>18} | {xin:>18} | {ea:>18}".format(
            it="it", xi="xi", fxi="f(xi)", dfxi="f'(xi)", xin="xi_next", ea="ea"
        )
    )
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.10e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xi:18.10f} | {r.fxi:18.10e} | {r.dfxi:18.10e} | {r.xi_next:18.10f} | {ea_display:>18}"
        )


def main():
    xi0 = 40.0  # Initial guess for the physics problem
    tol = 0.00001
    records = newton_raphson(xi0, tol=tol, max_iter=100)

    # Print C++ style progress mimic
    for idx, r in enumerate(records):
        if r.approx_error is None:
            err_print = "N/A (first)"
        else:
            err_print = f"{r.approx_error:.10e}"
        print(f"Iteration: {idx}")
        print(f"Absolute error: {err_print}")

    _print_table(records)

    out_csv = "newton_raphson_results.csv"
    out_plot = "newton_raphson_convergence.png"
    out_error_linear = "newton_raphson_error_linear.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)
    plot_error_linear(records, out_error_linear)

    final = records[-1]
    print(
        f"\nApproximate root: xi = {final.xi_next:.10f}, f(xi) = {f(final.xi_next):.10e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.10e}")
    print(
        f"Results saved to {out_csv}; convergence plot: {out_plot}; error plot: {out_error_linear}"
    )


if __name__ == "__main__":
    main()
