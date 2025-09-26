"""False Position (Regula-Falsi) Method implementation.

This script provides:
1. A reusable function `false_position` implementing the algorithm per lecture procedure.
2. Tracking of each iteration's bracket, root estimate, function value, and errors.
3. Plot of convergence (xr vs iteration) and absolute approximate error reduction (log scale).
4. Example usage when run as a script using f(x)=x^3 - x - 2 on [1,2].

Outputs (example run):
 - false_position_results.csv : Iteration data
 - false_position_convergence.png : Plot with two subplots (xr convergence & error decay)

The method formula used (derived from similar triangles / linear interpolation):
        xr = xu - fu * (xu - xl) / (fu - fl)
where fl = f(xl), fu = f(xu) and fl*fu < 0.

Stopping criteria:
 - Absolute approximate relative error ea = |(xr - xr_prev)/xr| < tol (after first iteration)
 - Or |f(xr)| < f_tol (tight function tolerance) if desired
 - Or maximum iterations reached
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional
import math
import csv
import os

import matplotlib.pyplot as plt


@dataclass
class IterationRecord:
    iteration: int
    xl: float
    xu: float
    xr: float
    fl: float
    fu: float
    fr: float
    approx_error: Optional[
        float
    ]  # approximate relative error (%), None for first iteration


def false_position(
    f: Callable[[float], float],
    xl: float,
    xu: float,
    tol: float = 1e-6,
    max_iter: int = 100,
    f_tol: float = 0.0,
) -> List[IterationRecord]:

    fl = f(xl)
    fu = f(xu)
    if fl == 0:
        return [IterationRecord(0, xl, xu, xl, fl, fu, fl, None)]
    if fu == 0:
        return [IterationRecord(0, xl, xu, xu, fl, fu, fu, None)]
    if fl * fu > 0:
        raise ValueError("f(xl) and f(xu) must have opposite signs (bracket the root)")

    records: List[IterationRecord] = []
    xr_prev: Optional[float] = None

    for i in range(1, max_iter + 1):
        # False position formula
        xr = xu - fu * (xu - xl) / (fu - fl)
        fr = f(xr)

        # Approximate relative error
        if xr_prev is None:
            ea = None
        else:
            if xr != 0:
                ea = abs((xr - xr_prev) / xr)
            else:
                ea = abs(xr - xr_prev)

        records.append(
            IterationRecord(i, xl, xu, xr, fl, fu, fr, ea if ea is None else ea)
        )

        # Check stopping criteria
        if fr == 0 or (f_tol > 0 and abs(fr) < f_tol) or (ea is not None and ea < tol):
            break

        # Update bracket – keep sign change
        if fl * fr < 0:  # Root in lower subinterval (between xl and xr)
            xu = xr
            fu = fr
        else:  # Root in upper subinterval (between xr and xu)
            xl = xr
            fl = fr

        xr_prev = xr

    return records


def save_results_csv(records: List[IterationRecord], filename: str) -> None:
    fieldnames = [
        "iteration",
        "xl",
        "xu",
        "xr",
        "f(xl)",
        "f(xu)",
        "f(xr)",
        "approx_rel_error",
    ]
    with open(filename, "w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "iteration": r.iteration,
                    "xl": r.xl,
                    "xu": r.xu,
                    "xr": r.xr,
                    "f(xl)": r.fl,
                    "f(xu)": r.fu,
                    "f(xr)": r.fr,
                    "approx_rel_error": (
                        r.approx_error if r.approx_error is not None else ""
                    ),
                }
            )


def plot_convergence(records: List[IterationRecord], filename: str) -> None:
    iterations = [r.iteration for r in records]
    xr_values = [r.xr for r in records]
    errors = [r.approx_error for r in records if r.approx_error is not None]
    error_iters = [r.iteration for r in records if r.approx_error is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Convergence of xr
    axes[0].plot(iterations, xr_values, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("xr estimate")
    axes[0].set_title("False Position Convergence of xr")
    axes[0].grid(True, ls=":")

    # Error decay (log scale)
    if errors:
        axes[1].semilogy(error_iters, errors, marker="o", color="tab:red")
        axes[1].set_ylabel("Approx. Relative Error")
    else:
        axes[1].text(
            0.5, 0.5, "No error data (only 1 iteration)", ha="center", va="center"
        )
    axes[1].set_xlabel("Iteration")
    axes[1].set_title("Error Reduction (log scale)")
    axes[1].grid(True, which="both", ls=":")

    fig.suptitle("False Position Method Convergence")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.close(fig)


def plot_error_linear(records: List[IterationRecord], filename: str) -> None:
    """Plot approximate relative error (linear scale) over iterations."""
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


def _print_table(records: List[IterationRecord]) -> None:
    header = (
        f"{'it':>3} | {'xl':>12} | {'xu':>12} | {'xr':>12} | {'f(xr)':>12} | {'ea':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xl:12.6f} | {r.xu:12.6f} | {r.xr:12.6f} | {r.fr:12.3e} | {ea_display:>12}"
        )


def example_function(x: float) -> float:
    """Physics-inspired function from provided C++ code.

    fnc(x) = (g * x / c) * (1 - exp(-(c/x)*t)) - 36
    with constants: g=9.81, c=15, t=10.
    """
    g = 9.81
    c = 15.0
    t = 10.0
    # Using math.e via exp for numerical stability
    return (g * x / c) * (1 - math.exp(-((c / x) * t))) - 36


def main():
    # New main logic replicating provided C++ false-position style code
    xl, xu = 40.0, 80.0  # initial bracket
    it = 0
    xr_old: Optional[float] = None
    records: List[IterationRecord] = []

    ea = float("inf")
    es = 1e-5  # stopping threshold (es in C++ code)

    while ea > es:
        fl = example_function(xl)
        fu = example_function(xu)
        xr = (xl * fu - xu * fl) / (fu - fl)  # false-position formula
        fr = example_function(xr)

        if it == 0:
            ea_iter = None
        else:
            ea_iter = abs((xr - xr_old) / xr) if xr != 0 else abs(xr - xr_old)
            ea = ea_iter  # update loop control value

        # Store iteration record
        records.append(
            IterationRecord(
                it + 1,
                xl,
                xu,
                xr,
                fl,
                fu,
                fr,
                ea_iter,
            )
        )

        print(f"Iteration: {it}")
        print(f"Absolute error: {ea_iter if ea_iter is not None else 'N/A (first)'}")

        if fr == 0:
            print(f"Exact root found: {xr}")
            break

        # Update bracket based on sign of f(xr)
        if fr < 0:
            xl = xr
        elif fr > 0:
            xu = xr
        else:
            break

        xr_old = xr
        it += 1

    # Output artifacts (reuse existing helpers)
    _print_table(records)
    out_csv = "false_position_results.csv"
    out_plot = "false_position_convergence.png"
    out_error_linear = "false_position_error_linear.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)
    plot_error_linear(records, out_error_linear)

    final = records[-1]
    print(
        f"\nApproximate root: xr = {final.xr:.10f}, f(xr) = {final.fr:.6e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.3e}")
    print(
        f"Results saved to {out_csv}; convergence plot: {out_plot}; error plot: {out_error_linear}"
    )


if __name__ == "__main__":
    main()
