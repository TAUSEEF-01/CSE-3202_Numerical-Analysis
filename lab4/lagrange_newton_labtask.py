import math
import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

try:
    import sympy as sp

    SYMPY = True
except Exception:
    SYMPY = False

try:
    from tabulate import tabulate

    TABULATE = True
except Exception:
    TABULATE = False


DATA_X = [0.0, 1.0, 2.5, 3.0, 4.5, 5.0, 6.0]
DATA_Y = [2.00000, 5.43750, 7.35160, 7.56250, 8.44530, 9.18750, 12.00000]
TARGET = 3.5
OUT_DIR = "d:/Downloads/DUCSE Documents/3-2/Mine/Numerical Analysis/Lab/CSE-3202_Numerical-Analysis/lab4"


def choose_nearest_nodes(x_nodes, y_nodes, target, m):
    idxs = sorted(range(len(x_nodes)), key=lambda i: (abs(x_nodes[i] - target), i))[:m]
    idxs_sorted = sorted(idxs, key=lambda i: x_nodes[i])
    return (
        [x_nodes[i] for i in idxs_sorted],
        [y_nodes[i] for i in idxs_sorted],
        idxs_sorted,
    )


def lagrange_poly_coeffs(x_nodes, y_nodes):
    """Return polynomial coefficients (highest-first) for Lagrange polynomial through given nodes using numpy.poly
    Also return sympy expression if sympy available."""

    n = len(x_nodes)
    poly = np.zeros(n)
    poly_total = np.poly1d([0.0])
    basis_polys = [] 

    for i in range(n):
        
        # basis polynomial Li(x) = prod_{j!=i} (x - xj)/(xi-xj)
        denom = 1.0
        numer_poly = np.poly1d([1.0])
        for j in range(n):
            if j == i:
                continue
            numer_poly = np.poly1d([1.0, -x_nodes[j]]) * numer_poly
            denom *= x_nodes[i] - x_nodes[j]
            
        Li = numer_poly * (1.0 / denom)
        basis_polys.append((i, Li, denom))
        poly_total = poly_total + Li * y_nodes[i] # multiply by y_nodes[i] 
        
    coeffs = poly_total.coeffs.tolist()
    sym_expr = None
    if SYMPY:
        x = sp.symbols("x")
        expr = sum(
            sp.Rational(1, 1)
            * y_nodes[i]
            * sp.prod(
                [
                    (x - sp.Rational(x_nodes[j]))
                    / (sp.Rational(x_nodes[i]) - sp.Rational(x_nodes[j]))
                    for j in range(n)
                    if j != i
                ]
            )
            for i in range(n)
        )
        sym_expr = sp.simplify(sp.expand(expr))
    return coeffs, sym_expr, basis_polys


def evaluate_poly_coeffs(coeffs, x):
    return np.polyval(coeffs, x)


def divided_difference_table(x_nodes, y_nodes, precision=12):
    n = len(x_nodes)
    table = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        table[i][0] = y_nodes[i]
        
    for j in range(1, n):
        for i in range(n - j):
            num = table[i + 1][j - 1] - table[i][j - 1]
            den = x_nodes[i + j] - x_nodes[i]
            table[i][j] = num / den
            
    # round for presentation
    tbl_rounded = [
        [round(table[i][j], precision) if j < n - i else "" for j in range(n)]
        for i in range(n)
    ]
    return table, tbl_rounded


def newton_eval_coeffs(dd_table, x_nodes, x): # get the value at x
    n = len(x_nodes)
    result = dd_table[0][0]
    prod = 1.0
    for j in range(1, n):
        prod *= x - x_nodes[j - 1]
        result += dd_table[0][j] * prod
    return result


def newton_poly_sym(dd_table, x_nodes):
    if not SYMPY:
        return None
    x = sp.symbols("x")
    n = len(x_nodes)
    expr = sp.Rational(0)
    for j in range(n):
        coeff = (
            sp.Rational(str(dd_table[0][j]))
            if not isinstance(dd_table[0][j], sp.Expr)
            else dd_table[0][j]
        )
        term = coeff
        for k in range(j):
            term = term * (x - sp.Rational(str(x_nodes[k])))
        expr = expr + term
    return sp.simplify(sp.expand(expr))


def format_coeffs(coeffs):
    return [("{:.6g}".format(c)) for c in coeffs]


def main():
    x_all = DATA_X
    y_all = DATA_Y
    target = TARGET

    lagrange_results = (
        []
    )  
    print("=" * 80)
    print("TASK 1: LAGRANGE INTERPOLATION")
    print("=" * 80)
    print(f"\nTarget point: x = {target}")
    print("Data points provided:")
    data_table = []
    for i, (xi, yi) in enumerate(zip(x_all, y_all)):
        data_table.append([i, xi, yi])
    if TABULATE:
        print(tabulate(data_table, headers=["i", "xi", "yi"], tablefmt="grid"))
    else:
        print(f"{'i':>3} {'xi':>8} {'yi':>10}")
        print("-" * 25)
        for row in data_table:
            print(f"{row[0]:>3} {row[1]:>8} {row[2]:>10.5f}")

    print("\n" + "-" * 80)
    print("Building Lagrange interpolants of degrees 2 to 6")
    print("-" * 80)
    for degree in range(2, 7):
        m = degree + 1
        x_sel, y_sel, idxs = choose_nearest_nodes(x_all, y_all, target, m)
        coeffs, sym_expr, basis_polys = lagrange_poly_coeffs(x_sel, y_sel)
        val = evaluate_poly_coeffs(coeffs, target)
        lagrange_results.append((degree, idxs, x_sel, y_sel, coeffs, sym_expr, val))

        print(f"\n[Degree {degree}] Using {m} nodes (indices {idxs}):")
        print(f"  Selected nodes: x = {x_sel}")

        # Print Lagrange basis functions
        print(f"\n  Lagrange Basis Functions:")
        if SYMPY:
            x_sym = sp.symbols("x")
            for i in range(len(x_sel)):
                numerator_terms = []
                denominator_terms = []
                for j in range(len(x_sel)):
                    if j != i:
                        numerator_terms.append(f"(x - {x_sel[j]})")
                        denominator_terms.append(f"({x_sel[i]} - {x_sel[j]})")
                numerator = " * ".join(numerator_terms)
                denominator = " * ".join(denominator_terms)
                print(f"    L{i}(x) = {numerator} / {denominator}")

        # Print the full Lagrange polynomial equation
        print(f"\n  Lagrange Polynomial P{degree}(x):")
        lagrange_terms = []
        for i in range(len(x_sel)):
            if y_sel[i] != 0:
                lagrange_terms.append(f"{y_sel[i]} * L{i}(x)")
        print(f"    P{degree}(x) = {' + '.join(lagrange_terms)}")

        # Print expanded polynomial form
        print(f"\n  Expanded form:")
        expanded_terms = []
        for i in range(len(coeffs) - 1, -1, -1):
            if abs(coeffs[i]) > 1e-10:  # Skip near-zero coefficients
                power = len(coeffs) - 1 - i
                if power == 0:
                    expanded_terms.append(f"{coeffs[i]:.6f}")
                elif power == 1:
                    expanded_terms.append(f"{coeffs[i]:.6f}*x")
                else:
                    expanded_terms.append(f"{coeffs[i]:.6f}*x^{power}")
        print(f"    P{degree}(x) = {' + '.join(expanded_terms)}")

        print(f"\n  P{degree}(3.5) = {val:.8f}")
        if SYMPY and sym_expr is not None and degree <= 3:
            print(f"  Sympy expanded: {sp.expand(sym_expr)}")
        print(f"  Coefficients (highest to lowest): {format_coeffs(coeffs)}")

    # produce convergence table for Lagrange
    print("\n" + "=" * 80)
    print("LAGRANGE CONVERGENCE TABLE")
    print("=" * 80)
    prev = None
    lag_table = []
    with open(OUT_DIR + "/lagrange_values.csv", "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["degree", "P_k(3.5)", "delta_k", "abs_error"])
        for degree, idxs, x_sel, y_sel, coeffs, sym_expr, val in lagrange_results:
            delta = "" if prev is None else val - prev
            abs_error = "" if prev is None else abs(val - prev)
            delta_str = "-" if prev is None else f"{delta:.6f}"
            error_str = "-" if prev is None else f"{abs_error:.6f}"
            lag_table.append([degree, f"{val:.8f}", delta_str, error_str])
            writer.writerow(
                [
                    degree,
                    "{:.8f}".format(val),
                    "" if prev is None else "{:.6f}".format(delta),
                    "" if prev is None else "{:.6f}".format(abs_error),
                ]
            )
            prev = val

    if TABULATE:
        print(
            tabulate(
                lag_table,
                headers=["Degree k", "Pk(3.5)", "Δk", "|Error|"],
                tablefmt="grid",
            )
        )
    else:
        print(f"{'Degree k':>10} {'Pk(3.5)':>15} {'Δk':>15} {'|Error|':>15}")
        print("-" * 57)
        for row in lag_table:
            print(f"{row[0]:>10} {row[1]:>15} {row[2]:>15} {row[3]:>15}")
    print(f"\nSaved to: {OUT_DIR}/lagrange_values.csv")

    # Plot convergence: degree vs delta_k for Lagrange
    degrees_lag = [
        degree for degree, idxs, x_sel, y_sel, coeffs, sym_expr, val in lagrange_results
    ]
    deltas_lag = []
    prev = None
    for degree, idxs, x_sel, y_sel, coeffs, sym_expr, val in lagrange_results:
        if prev is not None:
            deltas_lag.append(abs(val - prev))
        prev = val

    plt.figure(figsize=(9, 6))
    if len(deltas_lag) > 0:
        plt.semilogy(degrees_lag[1:], deltas_lag, marker="o", label="Lagrange |Δk|")
    plt.xlabel("Degree k")
    plt.ylabel("|Δk| = |P_k(3.5) - P_{k-1}(3.5)|")
    plt.title("Lagrange Interpolation Convergence")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/lagrange_convergence.png")
    print("\nSaved convergence plot to", OUT_DIR + "/lagrange_convergence.png")

    print("\n" + "=" * 80)
    print("TASK 2: NEWTON'S DIVIDED-DIFFERENCE INTERPOLATION")
    print("=" * 80)

    # Newton's divided-difference polynomial using nodes ordered by distance to target
    # Choose same nodes ordering strategy: start with nodes closest to target and keep that order
    # We'll use all 7 nodes but compute Nk for k=2..6 using the first k+1 nodes in that ordering
    ordering = sorted(range(len(x_all)), key=lambda i: (abs(x_all[i] - target), i))
    x_ordered = [x_all[i] for i in ordering]
    y_ordered = [y_all[i] for i in ordering]
    print(f"\nNode ordering strategy: Sorted by distance from x = {target}")
    print(f"Original indices: {ordering}")
    print(f"Ordered x values: {x_ordered}")
    print(f"Ordered y values: {y_ordered}")

    dd_table_full, dd_table_rounded = divided_difference_table(
        x_ordered, y_ordered, precision=10
    )

    print("\n" + "-" * 80)
    print("DIVIDED DIFFERENCE TABLE")
    print("-" * 80)

    # Format divided difference table
    n = len(x_ordered)
    dd_display = []
    headers = ["x_i", "f[x_i]"] + [f"f[x_i,...,x_i+{j}]" for j in range(1, n)]
    for i in range(n):
        row = [x_ordered[i], dd_table_rounded[i][0]]
        for j in range(1, n):
            if dd_table_rounded[i][j] != "":
                row.append(f"{dd_table_rounded[i][j]:.10g}")
            else:
                row.append("")
        dd_display.append(row)

    if TABULATE:
        print(tabulate(dd_display, headers=headers, tablefmt="grid"))
    else:
        # Manual table formatting
        col_widths = [12] * len(headers)
        header_line = "".join(f"{h:>{w}}" for h, w in zip(headers, col_widths))
        print(header_line)
        print("-" * len(header_line))
        for row in dd_display:
            row_line = "".join(f"{str(c):>{w}}" for c, w in zip(row, col_widths))
            print(row_line)

    # Save divided-difference table
    with open(OUT_DIR + "/divided_difference_table.csv", "w", newline="") as df:
        writer = csv.writer(df)
        n = len(x_ordered)
        header = ["x"] + [f"order_{j}" for j in range(n)]
        writer.writerow(header)
        for i in range(n):
            row = [x_ordered[i]] + [
                dd_table_rounded[i][j] if dd_table_rounded[i][j] != "" else ""
                for j in range(n)
            ]
            writer.writerow(row)
    print(f"\nSaved to: {OUT_DIR}/divided_difference_table.csv")

    # Evaluate Newton polynomials Nk for degrees k=2..6 using first k+1 nodes of ordered lists
    newton_results = []
    print("\n" + "-" * 80)
    print("Building Newton interpolants of degrees 2 to 6")
    print("-" * 80)
    for degree in range(2, 7):
        m = degree + 1
        x_sel = x_ordered[:m]
        y_sel = y_ordered[:m]
        dd, _ = divided_difference_table(x_sel, y_sel, precision=12)
        val = newton_eval_coeffs(dd, x_sel, target)
        sym_expr = None
        if SYMPY:
            sym_expr = newton_poly_sym(dd, x_sel)
        newton_results.append((degree, x_sel, y_sel, dd, sym_expr, val))

        print(f"\n[Degree {degree}] Using first {m} ordered nodes:")
        print(f"  Nodes: x = {x_sel}")
        print(f"  y values: {y_sel}")

        # Print Newton's divided difference formula step by step
        print(f"\n  Newton's Divided Difference Formula:")
        print(
            f"    N{degree}(x) = f[x0] + f[x0,x1](x-x0) + f[x0,x1,x2](x-x0)(x-x1) + ..."
        )

        # Print the actual coefficients and terms
        print(f"\n  Divided Difference Coefficients:")
        newton_terms = []
        for j in range(m):
            coeff = dd[0][j]
            print(f"    f[x0,...,x{j}] = {coeff:.10g}")

        # Build the Newton polynomial equation
        print(f"\n  Newton Polynomial N{degree}(x):")
        term_str = f"{dd[0][0]:.6f}"
        newton_equation = [term_str]

        for j in range(1, m):
            # Build the product term (x - x0)(x - x1)...(x - x_{j-1})
            prod_terms = []
            for k in range(j):
                prod_terms.append(f"(x - {x_sel[k]})")
            prod_str = " * ".join(prod_terms)

            coeff = dd[0][j]
            term = f"{coeff:.6f} * {prod_str}"
            newton_equation.append(term)

        print(f"    N{degree}(x) = {newton_equation[0]}")
        for term in newton_equation[1:]:
            print(f"             + {term}")

        # Print expanded polynomial form for all degrees
        print(f"\n  Expanded form:")
        # Build polynomial by expanding each term
        from numpy.polynomial import Polynomial

        poly_result = Polynomial([dd[0][0]])  # Start with constant term

        for j in range(1, m):
            # Build the product (x - x0)(x - x1)...(x - x_{j-1})
            prod_poly = Polynomial([1.0])
            for k in range(j):
                # Multiply by (x - x_k)
                prod_poly = prod_poly * Polynomial([-x_sel[k], 1.0])
            # Multiply by coefficient and add to result
            poly_result = poly_result + dd[0][j] * prod_poly

        # Get coefficients in ascending order (constant, x, x^2, ...)
        coeffs = poly_result.coef
        terms = []
        for i in range(len(coeffs) - 1, -1, -1):
            if abs(coeffs[i]) > 1e-10:  # Skip near-zero coefficients
                if i == 0:
                    terms.append(f"{coeffs[i]:.6f}")
                elif i == 1:
                    terms.append(f"{coeffs[i]:.6f}*x")
                else:
                    terms.append(f"{coeffs[i]:.6f}*x^{i}")
        print(f"    N{degree}(x) = {' + '.join(terms)}")

        # Evaluate at x = 3.5
        print(f"\n  Evaluating at x = 3.5:")
        eval_steps = [f"{dd[0][0]:.6f}"]
        result = dd[0][0]
        prod = 1.0

        for j in range(1, m):
            prod *= target - x_sel[j - 1]
            term_val = dd[0][j] * prod
            result += term_val

            prod_terms = []
            for k in range(j):
                prod_terms.append(f"(3.5 - {x_sel[k]})")
            prod_str = " * ".join(prod_terms)
            eval_steps.append(f"{dd[0][j]:.6f} * {prod_str} = {term_val:.6f}")

        for i, step in enumerate(eval_steps):
            if i == 0:
                print(f"    {step}")
            else:
                print(f"  + {step}")

        print(f"\n  N{degree}(3.5) = {val:.8f}")

        if SYMPY and degree <= 3 and sym_expr is not None:
            print(f"  Newton expanded: {sym_expr}")

    print("\n" + "=" * 80)
    print("NEWTON CONVERGENCE TABLE")
    print("=" * 80)
    prev = None
    newt_table = []
    with open(OUT_DIR + "/newton_values.csv", "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["degree", "N_k(3.5)", "delta_k", "abs_error"])
        for degree, x_sel, y_sel, dd, sym_expr, val in newton_results:
            delta = "" if prev is None else val - prev
            abs_error = "" if prev is None else abs(val - prev)
            delta_str = "-" if prev is None else f"{delta:.6f}"
            error_str = "-" if prev is None else f"{abs_error:.6f}"
            newt_table.append([degree, f"{val:.8f}", delta_str, error_str])
            writer.writerow(
                [
                    degree,
                    "{:.8f}".format(val),
                    "" if prev is None else "{:.6f}".format(delta),
                    "" if prev is None else "{:.6f}".format(abs_error),
                ]
            )
            prev = val

    if TABULATE:
        print(
            tabulate(
                newt_table,
                headers=["Degree k", "Nk(3.5)", "Δk", "|Error|"],
                tablefmt="grid",
            )
        )
    else:
        print(f"{'Degree k':>10} {'Nk(3.5)':>15} {'Δk':>15} {'|Error|':>15}")
        print("-" * 57)
        for row in newt_table:
            print(f"{row[0]:>10} {row[1]:>15} {row[2]:>15} {row[3]:>15}")
    print(f"\nSaved to: {OUT_DIR}/newton_values.csv")

    # Plot convergence: degree vs delta_k for Newton
    degrees_newt = [
        degree for degree, x_sel, y_sel, dd, sym_expr, val in newton_results
    ]
    deltas_newt = []
    prev = None
    for degree, x_sel, y_sel, dd, sym_expr, val in newton_results:
        if prev is not None:
            deltas_newt.append(abs(val - prev))
        prev = val

    plt.figure(figsize=(9, 6))
    if len(deltas_newt) > 0:
        plt.semilogy(
            degrees_newt[1:],
            deltas_newt,
            marker="s",
            label="Newton |Δk|",
            color="orange",
        )
    plt.xlabel("Degree k")
    plt.ylabel("|Δk| = |N_k(3.5) - N_{k-1}(3.5)|")
    plt.title("Newton Interpolation Convergence")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/newton_convergence.png")
    print("Saved convergence plot to", OUT_DIR + "/newton_convergence.png")

    # Combined convergence plot (Lagrange + Newton)
    plt.figure(figsize=(9, 6))
    if len(deltas_lag) > 0:
        plt.semilogy(degrees_lag[1:], deltas_lag, marker="o", label="Lagrange |Δk|")
    if len(deltas_newt) > 0:
        plt.semilogy(
            degrees_newt[1:],
            deltas_newt,
            marker="s",
            label="Newton |Δk|",
            color="orange",
        )
    plt.xlabel("Degree k")
    plt.ylabel("|Δk|")
    plt.title("Interpolation Convergence: Degree vs |Δk|")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR + "/combined_convergence.png")
    print("Saved combined convergence plot to", OUT_DIR + "/combined_convergence.png")

    print("\n" + "=" * 80)
    print("SUMMARY - ALL OUTPUT FILES GENERATED")
    print("=" * 80)
    print(f"CSV Files:")
    print(f"  - lagrange_values.csv")
    print(f"  - newton_values.csv")
    print(f"  - divided_difference_table.csv")
    print(f"\nPlot Files:")
    print(f"  - lagrange_convergence.png")
    print(f"  - newton_convergence.png")
    print(f"  - combined_convergence.png")
    print(f"\nAll files saved to: {OUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
