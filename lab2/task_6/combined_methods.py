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
    approx_error: Optional[float]


@dataclass
class NewtonIteration:
    iteration: int
    xi: float
    fxi: float
    dfxi: float
    xi_next: float
    approx_error: Optional[float]


@dataclass
class SecantIteration:
    iteration: int
    x_prev: float
    xi: float
    f_prev: float
    f_i: float
    xi_next: float
    approx_error: Optional[float]


def example_function(x: float) -> float:
    e = 2.71828  
    x_half = round(x / 2, 5)
    exp_term = round(pow(e, -x_half), 5)
    x_cubed = round(x * x * x, 5)
    ten_x = round(10 * x, 5)
    five_exp = round(5 * exp_term, 5)

    result = round(x_cubed - ten_x + five_exp - 2, 5)
    return result


def derivative_function(x: float) -> float:
    e = 2.71828  
    x_half = round(x / 2, 5)
    exp_term = round(pow(e, -x_half), 5)
    three_x_squared = round(3 * x * x, 5)
    derivative_exp = round((5 / 2) * exp_term, 5)

    result = round(three_x_squared - 10 - derivative_exp, 5)
    return result


# ========== BISECTION METHOD ==========
def bisection_method(
    f: Callable[[float], float],
    xl: float,
    xu: float,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> List[IterationRecord]:
    xl, xu = round(xl, 5), round(xu, 5)
    tol = round(tol, 5)

    fl = round(f(xl), 5)
    fu = round(f(xu), 5)

    if fl == 0:
        return [IterationRecord(1, xl, xu, xl, fl, fu, fl, None)]
    if fu == 0:
        return [IterationRecord(1, xl, xu, xu, fl, fu, fu, None)]
    if fl * fu > 0:
        raise ValueError("f(xl) and f(xu) must have opposite signs (bracket the root)")

    records: List[IterationRecord] = []
    xr_prev: Optional[float] = None

    for i in range(1, max_iter + 1):
        xl = round(xl, 5)
        xu = round(xu, 5)

        fl = round(f(xl), 5)
        fu = round(f(xu), 5)
        xr = round((xl + xu) / 2, 5)  
        fr = round(f(xr), 5)

        if xr_prev is None:
            ea = None
        else:
            if xr != 0:
                ea = round(abs((xr - xr_prev) / xr), 5)
            else:
                ea = round(abs(xr - xr_prev), 5)

        records.append(IterationRecord(i, xl, xu, xr, fl, fu, fr, ea))

        if fr == 0 or (ea is not None and ea < tol):
            break
        
        if fl * fr < 0:
            xu = round(xr, 5)
        else:
            xl = round(xr, 5)

        xr_prev = round(xr, 5)

    return records


# ========== FALSE POSITION METHOD ==========
def false_position_method(
    f: Callable[[float], float],
    xl: float,
    xu: float,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> List[IterationRecord]:
    xl, xu = round(xl, 5), round(xu, 5)
    tol = round(tol, 5)

    fl = round(f(xl), 5)
    fu = round(f(xu), 5)

    if fl == 0:
        return [IterationRecord(1, xl, xu, xl, fl, fu, fl, None)]
    if fu == 0:
        return [IterationRecord(1, xl, xu, xu, fl, fu, fu, None)]
    if fl * fu > 0:
        raise ValueError("f(xl) and f(xu) must have opposite signs (bracket the root)")

    records: List[IterationRecord] = []
    xr_prev: Optional[float] = None

    for i in range(1, max_iter + 1):
        xl = round(xl, 5)
        xu = round(xu, 5)

        fl = round(f(xl), 5)
        fu = round(f(xu), 5)
        xr = round((xl * fu - xu * fl) / (fu - fl), 5)  
        fr = round(f(xr), 5)

        if xr_prev is None:
            ea = None
        else:
            if xr != 0:
                ea = round(abs((xr - xr_prev) / xr), 5)
            else:
                ea = round(abs(xr - xr_prev), 5)

        records.append(IterationRecord(i, xl, xu, xr, fl, fu, fr, ea))

        if fr == 0 or (ea is not None and ea < tol):
            break

        
        if fr < 0:
            xl = round(xr, 5)
        elif fr > 0:
            xu = round(xr, 5)
        else:
            break

        xr_prev = round(xr, 5)

    return records


# ========== NEWTON-RAPHSON METHOD ==========
def newton_raphson_method(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 0.00001,
    max_iter: int = 100,
) -> List[NewtonIteration]:
    records: List[NewtonIteration] = []
    xi = round(x0, 5)
    xi_prev: Optional[float] = None
    tol = round(tol, 5)

    for it in range(max_iter):
        xi = round(xi, 5)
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


# ========== SECANT METHOD ==========
def secant_method(
    f: Callable[[float], float],
    x_prev: float,
    xi: float,
    tol: float = 0.00001,
    max_iter: int = 100,
) -> List[SecantIteration]:
    records: List[SecantIteration] = []
    x_prev = round(x_prev, 5)
    xi = round(xi, 5)
    tol = round(tol, 5)

    for it in range(max_iter):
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
        if f_next == 0:
            break

        if ea is not None and ea <= tol:
            break

        x_prev, xi = round(xi, 5), round(xi_next, 5)

    return records


# ========== PLOTTING FUNCTIONS ==========
def plot_method_convergence(records, method_name: str, filename: str) -> None:
    if isinstance(records[0], IterationRecord):
        iterations = [r.iteration for r in records]
        root_values = [r.xr for r in records]
        errors = [r.approx_error for r in records if r.approx_error is not None]
        error_iters = [r.iteration for r in records if r.approx_error is not None]
        ylabel = "xr estimate"
        title_var = "xr"
    elif isinstance(records[0], NewtonIteration):
        iterations = [r.iteration for r in records]
        root_values = [r.xi for r in records]
        errors = [r.approx_error for r in records if r.approx_error is not None]
        error_iters = [r.iteration for r in records if r.approx_error is not None]
        ylabel = "xi estimate"
        title_var = "xi"
    elif isinstance(records[0], SecantIteration):
        iterations = [r.iteration for r in records]
        root_values = [r.xi for r in records]
        errors = [r.approx_error for r in records if r.approx_error is not None]
        error_iters = [r.iteration for r in records if r.approx_error is not None]
        ylabel = "xi estimate"
        title_var = "xi"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Convergence plot
    axes[0].plot(iterations, root_values, marker="o")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel(ylabel)
    axes[0].set_title(f"{method_name} Convergence of {title_var}")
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

    fig.suptitle(f"{method_name}: Convergence and Error Analysis")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.close(fig)


# ========== TABLE PRINTING FUNCTIONS ==========
def print_bisection_table(records: List[IterationRecord]) -> None:
    print("BISECTION METHOD RESULTS:")
    header = (
        f"{'it':>3} | {'xl':>12} | {'xu':>12} | {'xr':>12} | {'f(xr)':>12} | {'ea':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xl:12.5f} | {r.xu:12.5f} | {r.xr:12.5f} | {r.fr:12.5f} | {ea_display:>12}"
        )


def print_false_position_table(records: List[IterationRecord]) -> None:
    print("\nFALSE POSITION METHOD RESULTS:")
    header = (
        f"{'it':>3} | {'xl':>12} | {'xu':>12} | {'xr':>12} | {'f(xr)':>12} | {'ea':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xl:12.5f} | {r.xu:12.5f} | {r.xr:12.5f} | {r.fr:12.5f} | {ea_display:>12}"
        )


def print_newton_table(records: List[NewtonIteration]) -> None:
    print("\nNEWTON-RAPHSON METHOD RESULTS:")
    header = f"{'it':>3} | {'xi':>12} | {'f(xi)':>12} | {'f\'(xi)':>12} | {'xi_next':>12} | {'ea':>12}"
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.xi:12.5f} | {r.fxi:12.5f} | {r.dfxi:12.5f} | {r.xi_next:12.5f} | {ea_display:>12}"
        )


def print_secant_table(records: List[SecantIteration]) -> None:
    print("\nSECANT METHOD RESULTS:")
    header = f"{'it':>3} | {'x_prev':>12} | {'xi':>12} | {'f(prev)':>12} | {'f(xi)':>12} | {'xi_next':>12} | {'ea':>12}"
    print(header)
    print("-" * len(header))
    for r in records:
        ea_display = f"{r.approx_error:.3e}" if r.approx_error is not None else "--"
        print(
            f"{r.iteration:3d} | {r.x_prev:12.5f} | {r.xi:12.5f} | {r.f_prev:12.5f} | {r.f_i:12.5f} | {r.xi_next:12.5f} | {ea_display:>12}"
        )


# ========== SAVE CSV FUNCTIONS ==========
def save_bisection_csv(records: List[IterationRecord], filename: str) -> None:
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


def save_newton_csv(records: List[NewtonIteration], filename: str) -> None:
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


def save_secant_csv(records: List[SecantIteration], filename: str) -> None:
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


def main():
    print("=" * 80)
    print("NUMERICAL METHODS FOR ROOT FINDING")
    print("Function: f(x) = x³ - 10x + 5e^(-x/2) - 2")
    print("=" * 80)

    xl, xu = round(0.1, 5), round(0.4, 5)
    tol = round(1e-5, 5)

    newton_x0 = round(1.5, 5)
    secant_x0 = round(1.5, 5)
    secant_x1 = round(2.0, 5)

    # ========== BISECTION METHOD ==========
    print("\n1. BISECTION METHOD")
    print("-" * 40)
    bisection_records = bisection_method(example_function, xl, xu, tol)
    print_bisection_table(bisection_records)

    bisection_root = bisection_records[-1].xr
    bisection_iterations = bisection_records[-1].iteration
    bisection_error = bisection_records[-1].approx_error

    print(f"\nBisection Method Result:")
    print(f"Root: {bisection_root:.5f}")
    print(f"f(root): {example_function(bisection_root):.5f}")
    print(f"Iterations: {bisection_iterations}")
    if bisection_error is not None:
        print(f"Final error: {bisection_error:.3e}")

    # ========== FALSE POSITION METHOD ==========
    print("\n\n2. FALSE POSITION METHOD")
    print("-" * 40)
    false_position_records = false_position_method(example_function, xl, xu, tol)
    print_false_position_table(false_position_records)

    fp_root = false_position_records[-1].xr
    fp_iterations = false_position_records[-1].iteration
    fp_error = false_position_records[-1].approx_error

    print(f"\nFalse Position Method Result:")
    print(f"Root: {fp_root:.5f}")
    print(f"f(root): {example_function(fp_root):.5f}")
    print(f"Iterations: {fp_iterations}")
    if fp_error is not None:
        print(f"Final error: {fp_error:.3e}")

    # ========== NEWTON-RAPHSON METHOD ==========
    print("\n\n3. NEWTON-RAPHSON METHOD")
    print("-" * 40)
    newton_records = newton_raphson_method(
        example_function, derivative_function, newton_x0, round(0.00001, 5)
    )
    print_newton_table(newton_records)

    newton_root = newton_records[-1].xi_next
    newton_iterations = newton_records[-1].iteration
    newton_error = newton_records[-1].approx_error

    print(f"\nNewton-Raphson Method Result:")
    print(f"Root: {newton_root:.5f}")
    print(f"f(root): {example_function(newton_root):.5f}")
    print(f"Iterations: {newton_iterations}")
    if newton_error is not None:
        print(f"Final error: {newton_error:.3e}")

    # ========== SECANT METHOD ==========
    print("\n\n4. SECANT METHOD")
    print("-" * 40)
    secant_records = secant_method(
        example_function, secant_x0, secant_x1, round(0.00001, 5)
    )
    print_secant_table(secant_records)

    secant_root = secant_records[-1].xi_next
    secant_iterations = secant_records[-1].iteration
    secant_error = secant_records[-1].approx_error

    print(f"\nSecant Method Result:")
    print(f"Root: {secant_root:.5f}")
    print(f"f(root): {example_function(secant_root):.5f}")
    print(f"Iterations: {secant_iterations}")
    if secant_error is not None:
        print(f"Final error: {secant_error:.3e}")

    # ========== COMPARISON OF ALL METHODS ==========
    print("\n\n" + "=" * 80)
    print("COMPARISON OF ALL METHODS")
    print("=" * 80)

    methods_data = [
        ("Bisection Method", bisection_root, bisection_iterations, bisection_error),
        ("False Position Method", fp_root, fp_iterations, fp_error),
        ("Newton-Raphson Method", newton_root, newton_iterations, newton_error),
        ("Secant Method", secant_root, secant_iterations, secant_error),
    ]

    print(
        f"{'Method':<25} | {'Root':<15} | {'f(root)':<12} | {'Iterations':<10} | {'Final Error':<12}"
    )
    print("-" * 85)

    for method_name, root, iterations, final_error in methods_data:
        f_root = example_function(root)
        error_str = f"{final_error:.5f}" if final_error is not None else "N/A"
        print(
            f"{method_name:<25} | {root:<15.5f} | {f_root:<12.5f} | {iterations:<10} | {error_str:<12}"
        )

    # # Calculate root differences
    # print(f"\nRoot Differences (compared to Bisection Method):")
    # bisection_ref = bisection_root
    # for method_name, root, _, _ in methods_data[1:]:  # Skip bisection method
    #     diff = round(abs(root - bisection_ref), 5)  # Use 5 decimal precision for difference
    #     print(f"{method_name:<25}: {diff:.5f}")

    # # ========== SAVE RESULTS AND GENERATE PLOTS ==========
    # print(f"\n\nSaving results and generating plots...")

    # Save CSV files
    save_bisection_csv(bisection_records, "combined_bisection_results.csv")
    save_bisection_csv(false_position_records, "combined_false_position_results.csv")
    save_newton_csv(newton_records, "combined_newton_raphson_results.csv")
    save_secant_csv(secant_records, "combined_secant_results.csv")

    # Generate plots
    plot_method_convergence(
        bisection_records, "Bisection Method", "combined_bisection_convergence.png"
    )
    plot_method_convergence(
        false_position_records,
        "False Position Method",
        "combined_false_position_convergence.png",
    )
    plot_method_convergence(
        newton_records,
        "Newton-Raphson Method",
        "combined_newton_raphson_convergence.png",
    )
    plot_method_convergence(
        secant_records, "Secant Method", "combined_secant_convergence.png"
    )

    # print("Results saved to CSV files:")
    # print("- combined_bisection_results.csv")
    # print("- combined_false_position_results.csv")
    # print("- combined_newton_raphson_results.csv")
    # print("- combined_secant_results.csv")

    # print("\nConvergence plots saved:")
    # print("- combined_bisection_convergence.png")
    # print("- combined_false_position_convergence.png")
    # print("- combined_newton_raphson_convergence.png")
    # print("- combined_secant_convergence.png")


if __name__ == "__main__":
    main()
