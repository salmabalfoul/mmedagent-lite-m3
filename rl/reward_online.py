"""
Reward Online Adaptatif pour MMedAgent-Lite
M3 - Reward Shaping Online
"""

import numpy as np

def project_simplex(v):
    """Projection sur le simplexe Delta^{n-1}."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n+1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0)

def adapt_weights(w, rewards_val, alpha=1e-4):
    """
    Mise à jour des poids w_i par descente de gradient sur L_val.
    
    Args:
        w: array(4,) - poids actuels [w_format, w_acc, w_sem, w_conf]
        rewards_val: array(N_val, 4) - composantes R_i sur D_val
        alpha: float - taux d'apprentissage
    
    Returns:
        w_new: array(4,) - poids mis à jour
    """
    grad = -np.mean(rewards_val, axis=0)
    w_new = w - alpha * grad
    w_new = project_simplex(w_new)
    return w_new

class AdaptiveReward:
    """Classe principale pour le reward adaptatif"""
    
    def __init__(self, w_init=None, alpha=1e-4):
        if w_init is None:
            self.w = np.array([0.25, 0.50, 0.15, 0.10])
        else:
            self.w = np.array(w_init)
        self.alpha = alpha
        self.history = [self.w.copy()]
    
    def compute(self, rewards):
        return np.dot(self.w, rewards)
    
    def update(self, rewards_val):
        self.w = adapt_weights(self.w, rewards_val, self.alpha)
        self.history.append(self.w.copy())
        return self.w