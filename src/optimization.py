import numpy as np
from scipy.optimize import line_search

def potential(x, edges):
    """
    Computes the potential function value.
    phi(x) = sum_{i != j} -log(||xi - xj||) + sum_{i~j} ||xi - xj||^2 + sum_i ||xi||^2
    """
    n = len(x) // 2
    x_reshaped = x.reshape((n, 2))
    
    # Repulsion: sum_{i != j} -log(||xi - xj||)
    repulsion = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = np.linalg.norm(x_reshaped[i] - x_reshaped[j])
            if dist > 1e-9:
                repulsion -= np.log(dist)
            else:
                repulsion += 1e5 # Penalty for collision
    
    # Attraction: sum_{i~j} ||xi - xj||^2
    # Assuming edges contains each edge once (u, v).
    attraction = 0
    for u, v in edges:
        dist_sq = np.linalg.norm(x_reshaped[u] - x_reshaped[v])**2
        attraction += dist_sq
    
    # Bounding: sum_i ||xi||^2
    bounding = np.sum(np.linalg.norm(x_reshaped, axis=1)**2)
    
    return repulsion + attraction + bounding

def gradient(x, edges):
    """
    Computes the gradient of the potential function.
    """
    n = len(x) // 2
    x_reshaped = x.reshape((n, 2))
    grad = np.zeros((n, 2))
    
    for k in range(n):
        # Repulsion gradient: -2 * sum_{j != k} (xk - xj) / ||xk - xj||^2
        grad_repk = np.zeros(2)
        for j in range(n):
            if k == j:
                continue
            diff = x_reshaped[k] - x_reshaped[j]
            dist_sq = np.linalg.norm(diff)**2
            if dist_sq > 1e-9:
                grad_repk += diff / dist_sq
        grad[k] -= 2 * grad_repk
        
        # Attraction gradient
        # Edges touching k
        grad_attrk = np.zeros(2)
        # Note: inefficient to scan edges every time, but n is small
        for u, v in edges:
            if u == k:
                grad_attrk += 2 * (x_reshaped[u] - x_reshaped[v])
            elif v == k:
                grad_attrk += 2 * (x_reshaped[v] - x_reshaped[u])
        grad[k] += grad_attrk
        
        # Bounding gradient: 2 * xk
        grad[k] += 2 * x_reshaped[k]
        
    return grad.flatten()

def hessian(x, edges):
    """
    Computes the Hessian of the potential function.
    Returns (2n, 2n) matrix.
    """
    n = len(x) // 2
    x_reshaped = x.reshape((n, 2))
    H = np.zeros((2 * n, 2 * n))
    
    # Helper for indices
    def idx(i): return slice(2*i, 2*i+2)
    
    # Initialize diagonal blocks with bounding term (2I)
    for i in range(n):
        H[idx(i), idx(i)] += 2 * np.eye(2)
        
    # Attraction terms
    for u, v in edges:
        # For edge (u, v):
        # H_uu += 2I, H_vv += 2I, H_uv -= 2I, H_vu -= 2I
        H[idx(u), idx(u)] += 2 * np.eye(2)
        H[idx(v), idx(v)] += 2 * np.eye(2)
        H[idx(u), idx(v)] -= 2 * np.eye(2)
        H[idx(v), idx(u)] -= 2 * np.eye(2)
        
    # Repulsion terms
    for k in range(n):
        for l in range(k + 1, n): # Loop pairs
            diff = x_reshaped[k] - x_reshaped[l]
            r2 = np.linalg.norm(diff)**2
            if r2 < 1e-9: continue
            
            # Block H_kl = 2/r^2 * (I - 2 * d*d.T / r^2)
            # This is derived for partial_xl of partial_xk (which is negative in potential)
            # Actually deriv is: 2/r^2 (I - 2 ddT/r^2)
            
            d_outer = np.outer(diff, diff)
            block = (2 / r2) * (np.eye(2) - 2 * d_outer / r2)
            
            H[idx(k), idx(l)] += block
            H[idx(l), idx(k)] += block
            
            # Diagonal contributions H_kk and H_ll accumulate -block
            H[idx(k), idx(k)] -= block
            H[idx(l), idx(l)] -= block
            
    return H

def steepest_descent(x0, edges, step_method='fixed', fixed_step=0.01, tol=1e-6, max_iter=1000, store_history=False):
    x = x0.copy()
    history = {'x': [x.copy()], 'grad_norm': [], 'potential': []}
    
    for i in range(max_iter):
        g = gradient(x, edges)
        gnorm = np.linalg.norm(g)
        history['grad_norm'].append(gnorm)
        history['potential'].append(potential(x, edges))
        
        if store_history:
            history['x'].append(x.copy())
            
        if gnorm < tol:
            break
            
        if step_method == 'fixed':
            alpha = fixed_step
        elif step_method == 'wolfe':
            # scipy line_search minimizes f(x + alpha * p)
            # direction p is -g
            p = -g
            res = line_search(potential, gradient, x, p, args=(edges,), c1=1e-4, c2=0.9)
            alpha = res[0]
            if alpha is None:
                alpha = 1e-4 # Fallback
        
        x = x - alpha * g # if using gradient directly
        # If using line_search, it returns alpha such that we move by alpha * p = alpha * (-g).
        # So x_new = x + alpha * p = x - alpha * g.
        
    return x, history

def newton_method(x0, edges, tol=1e-6, max_iter=100):
    x = x0.copy()
    history = {'grad_norm': [], 'potential': []}
    
    for i in range(max_iter):
        g = gradient(x, edges)
        H = hessian(x, edges)
        gnorm = np.linalg.norm(g)
        
        history['grad_norm'].append(gnorm)
        history['potential'].append(potential(x, edges))
        
        if gnorm < tol:
            break
            
        try:
            # Solve H * p = -g
            p = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            print("Hessian singular, breaking.")
            break
            
        # Line search on Newton direction
        res = line_search(potential, gradient, x, p, args=(edges,))
        alpha = res[0] 
        if alpha is None:
            alpha = 1.0 
            
        x = x + alpha * p
        
    return x, history
