import os
import csv
import math
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def y_exact(t: float) -> float:
    return math.exp(-math.cos(t) + (math.cos(t) ** 3) / 3.0 + 2.0 / 3.0)


def read_csv(path: str) -> List[Tuple[float, float, float, float]]:
    rows = []
    with open(path, newline='') as f:
        reader = csv.reader(f)
        # Guard: some CSVs include headers, others don't. Detect and skip header if present.
        first = next(reader, None)
        if first is None:
            return rows

        def parse_row(r):
            if not r:
                return None
            try:
                t = float(r[0])
                y_num = float(r[1])
                y_ex = float(r[2])
                err = float(r[3])
                return (t, y_num, y_ex, err)
            except Exception:
                return None

        # If the first row parses as numeric data, include it; otherwise treat it as header.
        parsed = parse_row(first)
        if parsed is not None:
            rows.append(parsed)

        for r in reader:
            pr = parse_row(r)
            if pr is None:
                continue
            rows.append(pr)
    return rows


def find_csvs(folder: str) -> Tuple[Dict[float, str], Dict[float, str]]:
    euler_files: Dict[float, str] = {}
    heun_files: Dict[float, str] = {}
    for fn in os.listdir(folder):
        if fn.startswith('euler2_h_') and fn.endswith('.csv'):
            try:
                h = float(fn.replace('euler2_h_', '').replace('.csv', ''))
                euler_files[h] = os.path.join(folder, fn)
            except Exception:
                pass
        if fn.startswith('heun2_h_') and fn.endswith('.csv'):
            try:
                h = float(fn.replace('heun2_h_', '').replace('.csv', ''))
                heun_files[h] = os.path.join(folder, fn)
            except Exception:
                pass
    return euler_files, heun_files


def main():
    folder = os.path.dirname(__file__)
    euler_files, heun_files = find_csvs(folder)
    h_values = sorted(set(list(euler_files.keys()) + list(heun_files.keys())))
    if not h_values:
        print('No CSV files found. Run `ode_lab2.py` first.')
        return

    # Prepare combined solution plot
    plt.figure(figsize=(10, 6))
    # plot fine exact curve
    t_fine = np.linspace(0.0, 5.0, 2001)
    y_fine = [y_exact(t) for t in t_fine]
    plt.plot(t_fine, y_fine, 'k-', label='Exact', linewidth=2)

    # colors and styles
    colors = plt.cm.viridis(np.linspace(0, 1, len(h_values)))

    for idx, h in enumerate(h_values):
        if h in euler_files:
            rows = read_csv(euler_files[h])
            t = [r[0] for r in rows]
            y = [r[1] for r in rows]
            plt.plot(t, y, linestyle='--', color=colors[idx], alpha=0.8, label=f'Euler h={h}')
        if h in heun_files:
            rows = read_csv(heun_files[h])
            t = [r[0] for r in rows]
            y = [r[1] for r in rows]
            plt.plot(t, y, linestyle=':', color=colors[idx], alpha=0.9, label=f'Heun h={h}')

    plt.xlabel('t')
    plt.ylabel('y(t)')
    plt.title('Combined solutions (Exact, Euler & Heun) for all h')
    plt.legend(ncol=2, fontsize='small')
    plt.grid(True)
    out1 = os.path.join(folder, 'combined_solution_ode2.png')
    plt.tight_layout()
    plt.savefig(out1)
    plt.close()
    print(f'Saved combined solution plot: {out1}')

    # Combined error plot (semilogy)
    plt.figure(figsize=(10, 6))
    for idx, h in enumerate(h_values):
        if h in euler_files:
            rows = read_csv(euler_files[h])
            t = [r[0] for r in rows]
            err = [r[3] for r in rows]
            plt.semilogy(t, err, linestyle='--', color=colors[idx], alpha=0.8, label=f'Euler err h={h}')
        if h in heun_files:
            rows = read_csv(heun_files[h])
            t = [r[0] for r in rows]
            err = [r[3] for r in rows]
            plt.semilogy(t, err, linestyle=':', color=colors[idx], alpha=0.9, label=f'Heun err h={h}')

    plt.xlabel('t')
    plt.ylabel('Absolute error')
    plt.title('Combined absolute error (Euler & Heun) for all h')
    plt.legend(ncol=2, fontsize='small')
    plt.grid(True, which='both', ls='--')
    out2 = os.path.join(folder, 'combined_error_ode2.png')
    plt.tight_layout()
    plt.savefig(out2)
    plt.close()
    print(f'Saved combined error plot: {out2}')


if __name__ == '__main__':
    main()
