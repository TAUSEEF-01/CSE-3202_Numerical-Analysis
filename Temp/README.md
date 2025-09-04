# Bisection Method (C)

Simple implementation of the Bisection (Binary Search) method for finding a root of a continuous function where f(a) and f(b) have opposite signs.

## Default Function

f(x) = x^3 - x - 2 (has a real root near 1.52138).
Modify the `f` function in `bisection.c` to solve for another function.

## Build

```
gcc bisection.c -o bisection -O2 -Wall -Wextra -pedantic -std=c11
```

(Use `clang` if preferred.)

## Run

```
./bisection a b tolerance max_iter
```

Example:

```
./bisection 1 2 1e-6 100
```

Sample output:

```
Root ≈ 1.5213797070
f(root) = -2.3841857910e-07
Iterations = 20
Estimated absolute error ≤ 9.5367431641e-07
```

## Notes

- Requires f(a)\*f(b) < 0.
- Error bound after termination is at most half the final interval width.
- Convergence is guaranteed for continuous functions with a sign change.

## Changing the Function

Edit:

```
static double f(double x) {
    return x * x * x - x - 2.0;
}
```

Replace with your target function. Recompile.

## Windows

On Windows using PowerShell:

```
gcc .\bisection.c -o bisection.exe -O2 -Wall -Wextra -pedantic -std=c11
./bisection.exe 1 2 1e-6 100
```
