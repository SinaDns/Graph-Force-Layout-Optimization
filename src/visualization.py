import matplotlib.pyplot as plt
import numpy as np

def plot_graph(x, edges, title="Graph Layout", show_labels=True):
    n = len(x) // 2
    x_reshaped = x.reshape((n, 2))
    
    plt.figure(figsize=(6, 6))
    
    # Draw edges
    for u, v in edges:
        p1 = x_reshaped[u]
        p2 = x_reshaped[v]
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', alpha=0.6)
        
    # Draw nodes
    plt.scatter(x_reshaped[:, 0], x_reshaped[:, 1], c='r', s=100, zorder=5)
    
    if show_labels:
        for i in range(n):
            plt.text(x_reshaped[i, 0]+0.02, x_reshaped[i, 1]+0.02, str(i), fontsize=12)
            
    plt.title(title)
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_convergence(grad_norms_list, labels_list, title="Convergence"):
    plt.figure(figsize=(10, 6))
    for grad_norms, label in zip(grad_norms_list, labels_list):
        plt.semilogy(grad_norms, label=label)
    
    plt.xlabel("Iteration")
    plt.ylabel("Gradient Norm (log scale)")
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.show()
