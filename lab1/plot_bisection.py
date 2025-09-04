import matplotlib.pyplot as plt
import pandas as pd

# Read the CSV file
df = pd.read_csv("bisection_plot.csv")

# Plot Absolute Error and Relative Error over iterations
plt.figure(figsize=(10, 6))
plt.plot(df["Iteration"], df["RelError"], marker="o", label="Relative Error")
# plt.plot(df["Iteration"], df["AbsError"], marker="x", label="Absolute Error")
plt.xlabel("Iteration")
plt.ylabel("Error")
plt.title("Bisection Method: Absolute and Relative Error over Iterations")
plt.yscale("log")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("bisection_errors.png")
plt.show()

# print("Error graph (absolute and relative) saved as 'bisection_errors.png'.")
# print("Check the PNG file for the output graph.")
# plt.xlabel("Iteration")
# plt.ylabel("Error")
# plt.title("Bisection Method: Error over Iterations")
# plt.yscale("log")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.savefig("bisection_errors.png")
# plt.show()

print(
    "Bisection result and graphs saved as 'bisection_mid_vs_fmid.png' and 'bisection_errors.png'."
)
print("Check the PNG files for the output graphs.")
