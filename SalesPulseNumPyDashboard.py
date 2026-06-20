import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# 1. Synthetic Sales Data
# -----------------------------
np.random.seed(42)

days = np.arange(1, 31)
sales = np.random.normal(loc=200, scale=20, size=30)

# -----------------------------
# 2. Statistics
# -----------------------------
mean_sales = np.mean(sales)
std_sales = np.std(sales)

# -----------------------------
# 3. Normalization
# -----------------------------
sales_normalized = (sales - mean_sales) / std_sales

# -----------------------------
# 4. Linear Regression (Manual)
# -----------------------------
x = days
y = sales

a = np.cov(x, y, bias=True)[0][1] / np.var(x)
b = mean_sales - a * np.mean(x)

future_days = np.arange(31, 36)
predictions = a * future_days + b

# -----------------------------
# 5. DASHBOARD (Matplotlib)
# -----------------------------

# Chart 1: Sales over time
plt.figure()
plt.plot(days, sales, marker='o')
plt.title("Daily Sales Trend")
plt.xlabel("Day")
plt.ylabel("Sales")
plt.grid(True)
plt.show()

# Chart 2: Distribution
plt.figure()
plt.hist(sales, bins=10)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

# Chart 3: Normalized data
plt.figure()
plt.plot(days, sales_normalized, marker='o')
plt.title("Normalized Sales Data")
plt.xlabel("Day")
plt.ylabel("Z-Score")
plt.grid(True)
plt.show()

# Chart 4: Forecast
plt.figure()
plt.plot(days, sales, label="Actual Sales", marker='o')
plt.plot(future_days, predictions, label="Forecast", marker='x')
plt.title("Sales Forecast (Linear Regression)")
plt.xlabel("Day")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# 6. Console Output Summary
# -----------------------------
print("=== SalesPulse Dashboard Summary ===")
print(f"Mean Sales: {mean_sales:.2f}")
print(f"Standard Deviation: {std_sales:.2f}")
print(f"Model Slope: {a:.4f}")
print(f"Model Intercept: {b:.4f}")
print("\nFuture Predictions:")
for d, p in zip(future_days, predictions):
    print(f"Day {d}: {p:.2f}")
