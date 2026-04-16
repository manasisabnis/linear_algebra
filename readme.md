# Student Performance Prediction using Linear Algebra

## Overview
This project demonstrates the application of Linear Algebra concepts to predict student performance using Least Squares Approximation. Real-world student data is transformed into a mathematical model to compute the best-fit solution when an exact solution does not exist.

## Objective
To predict a student's final marks based on features such as study hours, attendance, and assignment scores using matrix operations and projection techniques.

## Core Concept
The project is based on Least Squares Approximation using projection.

We solve:
Ax ≈ b

Since an exact solution may not exist, we compute:
x = (AᵀA)⁻¹Aᵀb

This gives the best approximation by projecting b onto the column space of A.

## Workflow
1. Load dataset (CSV)
2. Represent data as matrix A and vector b
3. Apply RREF (Gaussian Elimination) for simplification
4. Compute rank to determine independent features
5. Perform orthogonalization (Gram-Schmidt via QR decomposition)
6. Apply projection onto column space
7. Compute least squares solution
8. Generate predictions
9. Calculate error using ||Ax - b||
10. Analyze eigenvalues and diagonalization (conceptual)

## Linear Algebra Concepts Used
- Matrices and linear systems
- Gaussian elimination (RREF)
- Rank and linear independence
- Vector spaces (column space)
- Orthogonalization (Gram-Schmidt)
- Projection onto subspaces
- Least squares approximation
- Eigenvalues and eigenvectors
- Diagonalization

## Output
The program produces:
- Matrix representation (A and b)
- RREF and pivot columns
- Rank of matrix
- Orthogonal basis (Q matrix)
- Least squares coefficients
- Prediction equation
- Actual vs predicted values
- Error norm
- Graph visualization
- Prediction for new user input

## How to Run
1. Install dependencies:
   pip install numpy pandas matplotlib sympy

2. Run the program:
   python predict_performance_full.py

## Assumptions
- Linear relationship between input features and output
- Dataset is consistent with minimal noise

## Conclusion
This project shows how Linear Algebra transforms raw data into meaningful predictions using projection and least squares, forming the foundation of many regression models.

## Contributors
- Data and Matrix Representation
- RREF and Rank Analysis
- Projection and Least Squares
- Output, Visualization, and Advanced Concepts