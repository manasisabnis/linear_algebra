import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sympy import Matrix

# -------------------------------
# LOAD DATA
# -------------------------------
data = pd.read_csv("student_data.csv")

print("=== DATASET ===")
print(data.head())

# -------------------------------
# DYNAMIC SPLIT
# -------------------------------
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

feature_names = data.columns[:-1]
target_name = data.columns[-1]

print("\nFeatures:", list(feature_names))
print("Target:", target_name)

# -------------------------------
# MATRIX FORMATION
# -------------------------------
A = np.hstack((np.ones((X.shape[0], 1)), X))

print("\n=== MATRIX A ===")
print(A)

print("\n=== VECTOR b ===")
print(y)

# -------------------------------
# RREF
# -------------------------------
print("\n=== RREF ===")
M = Matrix(A)
rref_matrix, pivots = M.rref()
print(rref_matrix)
print("Pivot Columns:", pivots)

# -------------------------------
# RANK
# -------------------------------
rank = np.linalg.matrix_rank(A)
print("\nRank of A:", rank)

# -------------------------------
# GRAM-SCHMIDT (QR)
# -------------------------------
print("\n=== ORTHOGONALIZATION (QR) ===")
Q, R = np.linalg.qr(A)
print(Q)

# -------------------------------
# LEAST SQUARES
# -------------------------------
print("\n=== LEAST SQUARES ===")
x = np.linalg.inv(A.T @ A) @ A.T @ y

print("\nCoefficients:")
for i, val in enumerate(x):
    if i == 0:
        print(f"Intercept (β0): {val}")
    else:
        print(f"β{i} ({feature_names[i-1]}): {val}")

# Equation
print("\nPrediction Equation:")
equation = f"{x[0]:.2f}"
for i in range(1, len(x)):
    equation += f" + {x[i]:.2f}*{feature_names[i-1]}"
print(f"{target_name} = {equation}")

# -------------------------------
# PREDICTIONS FROM CSV
# -------------------------------
predicted = A @ x

print("\n=== ACTUAL vs PREDICTED ===")
for actual, pred in zip(y, predicted):
    print(f"Actual: {actual}, Predicted: {pred:.2f}")

# -------------------------------
# ERROR NORM
# -------------------------------
error = np.linalg.norm(predicted - y)
print("\nError Norm ||Ax - b|| =", error)

# -------------------------------
# EIGENVALUES & EIGENVECTORS
# -------------------------------
print("\n=== EIGENVALUES & EIGENVECTORS ===")
cov = A.T @ A
eigvals, eigvecs = np.linalg.eig(cov)

print("Eigenvalues:")
print(eigvals)

print("\nEigenvectors:")
print(eigvecs)

# -------------------------------
# DIAGONALIZATION
# -------------------------------
print("\n=== DIAGONALIZATION ===")
print("Matrix A^T A can be diagonalized as V D V^-1")

# -------------------------------
# USER INPUT (NOT HARDCODED)
# -------------------------------
print("\n=== ENTER NEW STUDENT DETAILS ===")

inputs = []
for col in feature_names:
    val = float(input(f"{col}: "))
    inputs.append(val)

new_student = np.array([1] + inputs)

user_prediction = new_student @ x

print("\nPredicted Final Score =", user_prediction)

# -------------------------------
# GRAPH (INCLUDING USER INPUT)
# -------------------------------

plt.figure()

# Actual data (blue dots)
plt.scatter(range(len(y)), y, label="Actual Data")

# Predicted trend (dashed line)
plt.plot(predicted, linestyle='--', label="Predicted Line")

# New student (big red dot)
plt.scatter(len(y), user_prediction, color='red', s=120, label="New Student")

# Highlight the new student with annotation
plt.annotate(f"{user_prediction:.1f}",
             (len(y), user_prediction),
             textcoords="offset points",
             xytext=(0,10),
             ha='center')

plt.xlabel("Student Index")
plt.ylabel("Marks")
plt.title("Student Performance Prediction")

plt.legend()
plt.grid(True)

plt.show()