import math
import csv
import os
from typing import Callable, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def f(t: float, y: float) -> float:
    return y * (math.sin(t) ** 3)


def y_exact(t: float) -> float:
    # exact: y = exp( -cos t + cos^3 t / 3 + 2/3 )
    return math.exp(-math.cos(t) + (math.cos(t) ** 3) / 3.0 + 2.0 / 3.0)


def euler_method(f: Callable[[float, float], float], t0: float, y0: float, h: float, t_end: float) -> List[Tuple[float, float]]:
    n_steps = int(round((t_end - t0) / h))
    t = t0
    y = y0
    results = [(t, y)]
    for i in range(n_steps):
        y = y + h * f(t, y)
        t = t + h
        results.append((t, y))
    return results


def heun_method(f: Callable[[float, float], float], t0: float, y0: float, h: float, t_end: float) -> List[Tuple[float, float]]:
    n_steps = int(round((t_end - t0) / h))
    t = t0
    y = y0
    results = [(t, y)]
    for i in range(n_steps):
        k1 = f(t, y)
        y_predict = y + h * k1
        k2 = f(t + h, y_predict)
        y = y + (h / 2.0) * (k1 + k2)
        t = t + h
        results.append((t, y))
    return results


def save_csv(path: str, headers: List[str], rows: List[Tuple[float, float, float, float]]):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in rows:
            writer.writerow(r)


def print_table(title: str, rows: List[Tuple[float, float, float, float]]):
    print(title)
    # Column headers matching the numeric formatting below
    print(f"{'t':6} {'y_numerical':18} {'y_exact':18} {'abs_error':12}")
    for t, y_num, y_ex, err in rows:
        print(f"{t:13.12g} {y_num:18.15g} {y_ex:18.15g} {err:18.15g}")


def print_sampled_table(title: str, rows: List[Tuple[float, float, float, float]], sample_step: float = 0.1, t_end: float = 5.0):
    # Build a lookup from rounded t to row for exact matching
    lookup = {round(r[0], 10): r for r in rows}
    print(title)
    # Column headers aligned with the printed numeric columns
    print(f"{'t':6} {'y_numerical':18} {'y_exact':18} {'abs_error':12}")
    t = 0.0
    while t <= t_end + 1e-12:
        key = round(t, 10)
        row = lookup.get(key)
        if row is not None:
            tt, y_num, y_ex, err = row
            print(f"{tt:6.4f} {y_num:18.12g} {y_ex:18.12g} {err:12.6g}")
        else:
            # if not found (shouldn't happen for divisors of 0.1), attempt nearest
            nearest = min(rows, key=lambda r: abs(r[0] - t))
            tt, y_num, y_ex, err = nearest
            print(f"{tt:6.4f} {y_num:18.12g} {y_ex:18.12g} {err:12.6g}  # nearest")
        t += sample_step


def run_all():
    out_dir = os.path.dirname(__file__)
    t0 = 0.0
    y0 = 1.0
    t_end = 5.0
    h_values = [0.1, 0.005, 0.001, 0.0005, 0.0001]

    # For each h, compute Euler and Heun, save CSV and plot combined solution
    for h in h_values:
        print(f"\nProcessing h = {h}")
        euler_res = euler_method(f, t0, y0, h, t_end)
        heun_res = heun_method(f, t0, y0, h, t_end)

        # Build rows: t, y_num, y_exact, abs_err
        rows_euler = [(t, y, y_exact(t), abs(y - y_exact(t))) for (t, y) in euler_res]
        rows_heun = [(t, y, y_exact(t), abs(y - y_exact(t))) for (t, y) in heun_res]

        # CSVs
        csv_euler = os.path.join(out_dir, f"euler2_h_{h}.csv")
        csv_heun = os.path.join(out_dir, f"heun2_h_{h}.csv")
        save_csv(csv_euler, ["t", "y_euler", "y_exact", "abs_error"], rows_euler)
        save_csv(csv_heun, ["t", "y_heun", "y_exact", "abs_error"], rows_heun)
        print(f"Saved: {csv_euler}")
        print(f"Saved: {csv_heun}")

        # Print sampled tables to terminal (every 0.1 step)
        print_sampled_table(f"\nEuler method sampled table (h={h}, dt=0.1):", rows_euler, sample_step=0.1, t_end=t_end)
        print_sampled_table(f"\nHeun method sampled table (h={h}, dt=0.1):", rows_heun, sample_step=0.1, t_end=t_end)

        # Plot combined solutions for this h
        ts = [r[0] for r in rows_euler]
        ys_exact = [r[2] for r in rows_euler]
        ys_euler = [r[1] for r in rows_euler]
        ys_heun = [r[1] for r in rows_heun]

        plt.figure(figsize=(10, 6))
        plt.plot(ts, ys_exact, label='Exact', color='black')
        plt.plot(ts, ys_euler, label='Euler', linestyle='--')
        plt.plot(ts, ys_heun, label='Heun', linestyle=':')
        plt.xlabel('t')
        plt.ylabel('y(t)')
        plt.title(f'Solutions for h = {h}')
        plt.legend()
        plt.grid(True)
        png_path = os.path.join(out_dir, f'ode2_comparison_h_{h}.png')
        plt.tight_layout()
        plt.savefig(png_path)
        plt.close()
        print(f"Saved plot: {png_path}")

        # Error plot (absolute error vs t) for both methods
        plt.figure(figsize=(10, 6))
        plt.plot(ts, [r[3] for r in rows_euler], label='Euler abs error')
        plt.plot(ts, [r[3] for r in rows_heun], label='Heun abs error')
        plt.yscale('log')
        plt.xlabel('t')
        plt.ylabel('Absolute error')
        plt.title(f'Absolute error vs t (h = {h})')
        plt.legend()
        plt.grid(True, which='both', ls='--')
        png_err = os.path.join(out_dir, f'ode2_error_h_{h}.png')
        plt.tight_layout()
        plt.savefig(png_err)
        plt.close()
        print(f"Saved error plot: {png_err}")


if __name__ == '__main__':
    run_all()
