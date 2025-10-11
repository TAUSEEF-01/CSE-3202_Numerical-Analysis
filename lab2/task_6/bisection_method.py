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


def bisection_method(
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
    axes[0].set_title("Bisection Method Convergence of xr")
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

    fig.suptitle("Bisection Method: Convergence and Error Analysis")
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
    e = 2.71828  # Using 5 decimal places for e
    # Round intermediate calculations to 5 decimal places
    x_half = round(x / 2, 5)
    exp_term = round(pow(e, -x_half), 5)
    x_cubed = round(x * x * x, 5)
    ten_x = round(10 * x, 5)
    five_exp = round(5 * exp_term, 5)

    result = round(x_cubed - ten_x + five_exp - 2, 5)
    return result


def main():
    xl, xu = round(0.1, 5), round(0.4, 5)  # Initialize with 5 decimal precision
    it = 0
    xr_old: Optional[float] = None
    records: List[IterationRecord] = []

    ea = float("inf")
    es = round(1e-5, 5)  # stopping threshold (es in C++ code) with 5 decimal precision

    while ea > es:
        # Round all calculations to 5 decimal places to avoid round-off errors
        xl = round(xl, 5)
        xu = round(xu, 5)

        fl = round(example_function(xl), 5)
        fu = round(example_function(xu), 5)
        # xr = (xl * fu - xu * fl) / (fu - fl)  # false-position formula
        xr = round((xl + xu) / 2, 5)
        fr = round(example_function(xr), 5)

        if it == 0:
            ea_iter = None
        else:
            if xr != 0:
                ea_iter = round(abs((xr - xr_old) / xr), 5)
            else:
                ea_iter = round(abs(xr - xr_old), 5)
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
        if fl * fr < 0:
            xu = round(xr, 5)
        else:
            xl = round(xr, 5)
        # else:
        #     break

        xr_old = round(xr, 5)
        it += 1

    # Output artifacts (reuse existing helpers)
    _print_table(records)
    out_csv = "bisection_method_results.csv"
    out_plot = "bisection_method_convergence.png"
    save_results_csv(records, out_csv)
    plot_convergence(records, out_plot)

    final = records[-1]
    print(
        f"\nApproximate root: xr = {final.xr:.10f}, f(xr) = {final.fr:.6e}, iterations = {final.iteration}"
    )
    if final.approx_error is not None:
        print(f"Final approximate relative error: {final.approx_error:.3e}")
    print(
        f"Results saved to {out_csv}; combined convergence and error plot: {out_plot}"
    )


if __name__ == "__main__":
    main()
