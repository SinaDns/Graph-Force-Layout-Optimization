# Graph Force Layout Optimization

This project implements an unconstrained optimization algorithm to draw graphs in the 2D plane. It minimizes a potential function designed to:
1. Repel unconnected nodes (Logarithmic repulsion).
2. Attract connected nodes (Quadratic attraction).
3. Keep nodes near the origin (Quadratic bounding).

## Problem Statement

Given a graph $G=(V, E)$, find positions $x_1, \dots, x_n \in \mathbb{R}^2$ that minimize:

$$ \varphi(x_1, \dots, x_n) = \sum_{i \neq j} -\log(\|x_i - x_j\|) + \sum_{i \sim j} \|x_i - x_j\|^2 + \sum_{i} \|x_i\|^2 $$

## Structure

- `src/`: Contains the core implementation.
  - `optimization.py`: Gradient, Hessian, and algorithms (Steepest Descent, Newton's Method).
  - `graph_utils.py`: Graph definitions (Petersen graph).
  - `visualization.py`: Plotting utilities.
- `notebooks/`:
  - `Analysis.ipynb`: Detailed analysis and results matching the homework requirements.

## Usage

1. Install requirements: `pip install -r requirements.txt`
2. Run the notebook `notebooks/Analysis.ipynb` to see the results.

## Algorithms
- Steepest Descent (Fixed Step & Wolfe Line Search)
- Newton's Method
