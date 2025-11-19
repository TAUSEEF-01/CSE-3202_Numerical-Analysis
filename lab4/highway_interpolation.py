import csv
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

try:
    from tabulate import tabulate
    TABULATE = True
except Exception:
    TABULATE = False

# Sensor data: distances (km) and temperatures (C)
X = [0, 10, 20, 35, 50, 65, 80, 90, 100]
Y = [25.0, 26.7, 29.4, 33.2, 35.5, 36.1, 37.8, 38.9, 40.0]
TARGET = 45.0
OUT_DIR = "d:/Downloads/DUCSE Documents/3-2/Mine/Numerical Analysis/Lab/CSE-3202_Numerical-Analysis/lab4"


def choose_nearest_nodes(x_nodes: List[float], y_nodes: List[float], target: float, m: int):
    idxs = sorted(range(len(x_nodes)), key=lambda i: (abs(x_nodes[i] - target), i))[:m]
    idxs_sorted = sorted(idxs, key=lambda i: x_nodes[i])
    return (
        [x_nodes[i] for i in idxs_sorted],
        [y_nodes[i] for i in idxs_sorted],
        idxs_sorted,
    )


def lagrange_poly_coeffs(x_nodes: List[float], y_nodes: List[float]):
    n = len(x_nodes)
    poly_total = np.poly1d([0.0])
    for i in range(n):
        denom = 1.0
        numer_poly = np.poly1d([1.0])
        for j in range(n):
            if j == i:
                continue
            numer_poly = np.poly1d([1.0, -x_nodes[j]]) * numer_poly
            denom *= x_nodes[i] - x_nodes[j]
        Li = numer_poly * (1.0 / denom)
        poly_total = poly_total + Li * y_nodes[i]
    coeffs = poly_total.coeffs.tolist()  # highest-first
    return coeffs


def evaluate_poly_coeffs(coeffs: List[float], x: float) -> float:
    return float(np.polyval(coeffs, x))


def divided_difference_table(x_nodes: List[float], y_nodes: List[float]):
    n = len(x_nodes)
    table = [[0.0] * n for _ in range(n)]
    for i in range(n):
        table[i][0] = y_nodes[i]
    for j in range(1, n):
        for i in range(n - j):
            num = table[i + 1][j - 1] - table[i][j - 1]
            den = x_nodes[i + j] - x_nodes[i]
            table[i][j] = num / den
    return table


def newton_eval(dd_table, x_nodes: List[float], x: float) -> float:
    n = len(x_nodes)
    result = dd_table[0][0]
    prod = 1.0
    for j in range(1, n):
        prod *= x - x_nodes[j - 1]
        result += dd_table[0][j] * prod
    return float(result)


def build_newton_coeff_poly(dd_table, x_nodes: List[float]):
    # Returns numpy.polynomial.Polynomial (ascending coefficients)
    from numpy.polynomial import Polynomial

    n = len(x_nodes)
    poly_result = Polynomial([dd_table[0][0]])
    for j in range(1, n):
        prod_poly = Polynomial([1.0])
        for k in range(j):
            prod_poly = prod_poly * Polynomial([-x_nodes[k], 1.0])
        poly_result = poly_result + dd_table[0][j] * prod_poly
    # Convert to highest-first to match lagrange format
    return list(reversed(poly_result.coef.tolist()))


def format_coeffs(coeffs: List[float]) -> List[str]:
    return ["{:.6g}".format(c) for c in coeffs]


def print_table(headers: List[str], rows: List[List]):
    if TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        widths = [max(len(str(h)), *(len(str(row[i])) for row in rows)) + 2 for i, h in enumerate(headers)]
        header_line = "".join(f"{h:>{w}}" for h, w in zip(headers, widths))
        print(header_line)
        print("-" * len(header_line))
        for row in rows:
            print("".join(f"{str(c):>{w}}" for c, w in zip(row, widths)))


def run():
    print("=" * 90)
    print("Highway Temperature Interpolation (Lagrange and Newton)")
    print("=" * 90)
    print(f"Target position: x = {TARGET} km\n")

    # Show data
    data_rows = [[i, X[i], Y[i]] for i in range(len(X))]
    print("Sensor data (distance km, temperature C):")
    print_table(["i", "x (km)", "T (C)"], data_rows)

    # Degrees to evaluate at target
    degrees = [2, 3, 4, len(X) - 1]  # 2,3,4,8

    # Lagrange evaluation at TARGET using nearest nodes for k=2..4 and all nodes for full-degree
    lag_results = []  # (deg, nodes_idx, coeffs, value)
    print("\n" + "-" * 90)
    print("Lagrange interpolation at x = 45 km (degrees 2,3,4,full)")
    print("-" * 90)
    for deg in degrees:
        m = deg + 1
        if deg == len(X) - 1:
            x_sel, y_sel, idxs = X[:], Y[:], list(range(len(X)))
        else:
            x_sel, y_sel, idxs = choose_nearest_nodes(X, Y, TARGET, m)
        coeffs = lagrange_poly_coeffs(x_sel, y_sel)
        val = evaluate_poly_coeffs(coeffs, TARGET)
        lag_results.append((deg, idxs, coeffs, val))

        # Expanded form string
        terms = []
        n = len(coeffs)
        for i, c in enumerate(coeffs):
            p = n - 1 - i
            if abs(c) < 1e-12:
                continue
            if p == 0:
                terms.append(f"{c:.6f}")
            elif p == 1:
                terms.append(f"{c:.6f}*x")
            else:
                terms.append(f"{c:.6f}*x^{p}")
        print(f"[deg {deg}] nodes idx {idxs}\n  P{deg}(x) = " + " + ".join(terms))
        print(f"  P{deg}(45) = {val:.8f} C\n")

    lag_rows = [[d, idxs, f"{v:.8f}"] for (d, idxs, _, v) in lag_results]
    print("Lagrange summary at 45 km:")
    print_table(["degree", "node indices", "T(45) C"], lag_rows)

    # Newton evaluation at TARGET using nodes ordered by distance then first m nodes
    newt_results = []  # (deg, x_sel, coeffs, value)
    ordering = sorted(range(len(X)), key=lambda i: (abs(X[i] - TARGET), i))
    x_ordered = [X[i] for i in ordering]
    y_ordered = [Y[i] for i in ordering]

    print("\n" + "-" * 90)
    print("Newton's divided differences at x = 45 km (degrees 2,3,4,full)")
    print("-" * 90)
    for deg in degrees:
        m = deg + 1
        x_sel = x_ordered[:m]
        y_sel = y_ordered[:m]
        dd = divided_difference_table(x_sel, y_sel)
        val = newton_eval(dd, x_sel, TARGET)
        coeffs_newton_high_first = build_newton_coeff_poly(dd, x_sel)
        newt_results.append((deg, coeffs_newton_high_first, val))

        # Expanded form
        terms = []
        n = len(coeffs_newton_high_first)
        for i, c in enumerate(coeffs_newton_high_first):
            p = n - 1 - i
            if abs(c) < 1e-12:
                continue
            if p == 0:
                terms.append(f"{c:.6f}")
            elif p == 1:
                terms.append(f"{c:.6f}*x")
            else:
                terms.append(f"{c:.6f}*x^{p}")
        print(f"[deg {deg}]\n  N{deg}(x) = " + " + ".join(terms))
        print(f"  N{deg}(45) = {val:.8f} C\n")

    newt_rows = [[d, f"{v:.8f}"] for (d, _, v) in newt_results]
    print("Newton summary at 45 km:")
    print_table(["degree", "T(45) C"], newt_rows)

    # Convergence curves (|Δk| vs degree) at the target for each method
    def deltas(vals: List[float]) -> List[float]:
        out = []
        prev = None
        for v in vals:
            if prev is not None:
                out.append(abs(v - prev))
            prev = v
        return out

    lag_vals = [v for (_, _, _, v) in lag_results]
    newt_vals = [v for (_, _, v) in newt_results]
    lag_degrees = [d for (d, _, _, _) in lag_results]
    newt_degrees = [d for (d, _, _) in newt_results]
    lag_deltas = deltas(lag_vals)
    newt_deltas = deltas(newt_vals)

    # Save CSV summaries
    with open(OUT_DIR + "/highway_lagrange_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["degree", "T(45)"])
        for (d, _, _, v) in lag_results:
            w.writerow([d, f"{v:.8f}"])

    with open(OUT_DIR + "/highway_newton_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["degree", "T(45)"])
        for (d, _, v) in newt_results:
            w.writerow([d, f"{v:.8f}"])

    # Convergence plot
    plt.figure(figsize=(9, 6))
    if len(lag_deltas) > 0:
        plt.semilogy(lag_degrees[1:], lag_deltas, marker="o", label="Lagrange |Δk|")
    if len(newt_deltas) > 0:
        plt.semilogy(newt_degrees[1:], newt_deltas, marker="s", label="Newton |Δk|", color="orange")
    plt.xlabel("Degree k")
    plt.ylabel("|Δk|")
    plt.title("Convergence at x = 45 km")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/highway_convergence.png")
    print("\nSaved convergence plot:", OUT_DIR + "/highway_convergence.png")

    # Interpolation curves for multiple degrees
    xx = np.linspace(0, 100, 400)

    # Plot Lagrange curves for all degrees
    plt.figure(figsize=(12, 7))
    for (deg, idxs, coeffs, _) in lag_results:
        yy = np.polyval(coeffs, xx)
        plt.plot(xx, yy, label=f"Lagrange deg {deg}")
    plt.scatter(X, Y, c="k", s=50, zorder=5, label="Sensors")
    plt.xlabel("Distance x (km)")
    plt.ylabel("Temperature T(x) (°C)")
    plt.title("Lagrange Interpolation Curves (Multiple Degrees)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/highway_lagrange_curves.png")
    print("Saved Lagrange curves:", OUT_DIR + "/highway_lagrange_curves.png")

    # Plot Newton curves for all degrees
    plt.figure(figsize=(12, 7))
    for (deg, coeffs, _) in newt_results:
        yy = np.polyval(coeffs, xx)
        plt.plot(xx, yy, label=f"Newton deg {deg}")
    plt.scatter(X, Y, c="k", s=50, zorder=5, label="Sensors")
    plt.xlabel("Distance x (km)")
    plt.ylabel("Temperature T(x) (°C)")
    plt.title("Newton Interpolation Curves (Multiple Degrees)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/highway_newton_curves.png")
    print("Saved Newton curves:", OUT_DIR + "/highway_newton_curves.png")

    # Combined plot: full-degree from both methods (should coincide)
    coeffs_full_l = lagrange_poly_coeffs(X, Y)
    yy_l = np.polyval(coeffs_full_l, xx)
    dd_full = divided_difference_table(X, Y)
    coeffs_full_n = build_newton_coeff_poly(dd_full, X)
    yy_n = np.polyval(coeffs_full_n, xx)

    plt.figure(figsize=(10, 6))
    plt.plot(xx, yy_l, label="Lagrange (full-degree)", linewidth=2)
    plt.plot(xx, yy_n, "--", label="Newton (full-degree)", linewidth=2)
    plt.scatter(X, Y, c="k", s=50, zorder=5, label="Sensors")
    plt.xlabel("Distance x (km)")
    plt.ylabel("Temperature T(x) (°C)")
    plt.title("Highway Temperature Interpolation (Both Methods)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/highway_interpolation_curve.png")
    print("Saved combined interpolation curve:", OUT_DIR + "/highway_interpolation_curve.png")

    # Stability discussion (quick quantitative proxy: sum of |Δk| across degrees)
    stab_l = sum(lag_deltas)
    stab_n = sum(newt_deltas)
    print("\n" + "-" * 90)
    print("Stability comparison (smaller total |Δk| indicates smoother convergence):")
    print(f"  Lagrange total |Δk|: {stab_l:.6e}")
    print(f"  Newton   total |Δk|: {stab_n:.6e}")
    if stab_l < stab_n:
        print("  Observation: Lagrange shows slightly more stable convergence here.")
    elif stab_n < stab_l:
        print("  Observation: Newton shows slightly more stable convergence here.")
    else:
        print("  Observation: Both methods show similar stability here.")


if __name__ == "__main__":
    run()
