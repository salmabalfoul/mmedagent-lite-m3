"""
simulations/compute_matrices.py
================================
Calcul des matrices numériques pour la Section Annexe A du rapport M3.
Auteurs : Rim Oumami, Salma Balfoul
Date    : Avril 2026

Usage :
    python simulations/compute_matrices.py

Sortie :
    - Affichage console des matrices
    - Fichier results/matrices_results.json
"""

import numpy as np
from scipy.linalg import inv
import json
import os

# ── Reproductibilité ──────────────────────────────────────
np.random.seed(42)

# ── Paramètres ────────────────────────────────────────────
N   = 50    # nombre de réponses de référence
d   = 8     # dimension (réduite pour affichage ; prod : 384)
lam = 1e-3  # paramètre de régularisation Tikhonov

# ── Simulation d'embeddings médicaux PathVQA ─────────────
# Cluster 1 : questions fermées (oui/non)
cluster1 = np.random.multivariate_normal(
    mean=np.array([0.8, 0.6, 0.1, 0.2, 0.3, 0.1, 0.5, 0.4]),
    cov=0.05 * np.eye(d), size=25)

# Cluster 2 : questions ouvertes
cluster2 = np.random.multivariate_normal(
    mean=np.array([0.2, 0.3, 0.7, 0.8, 0.5, 0.6, 0.2, 0.9]),
    cov=0.12 * np.eye(d), size=25)

embeddings = np.vstack([cluster1, cluster2])

# Normalisation à norme unitaire (comme sentence-transformers)
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# ── Matrice de covariance empirique ──────────────────────
e_bar     = np.mean(embeddings, axis=0)
diff      = embeddings - e_bar
Sigma_hat = (diff.T @ diff) / (N - 1)

# ── Régularisation de Tikhonov ───────────────────────────
Sigma_lambda = Sigma_hat + lam * np.eye(d)

# ── Inversion ────────────────────────────────────────────
Sigma_inv = inv(Sigma_lambda)

# ── Vérification numérique ───────────────────────────────
residual = np.linalg.norm(Sigma_lambda @ Sigma_inv - np.eye(d), 'fro')
print(f"‖Σ·Σ⁻¹ − I‖_F = {residual:.2e}  (doit être < 1e-12)")

# ── Valeurs propres ──────────────────────────────────────
eigenvalues = sorted(np.linalg.eigvalsh(Sigma_lambda))
lambda_min  = eigenvalues[0]
lambda_max  = eigenvalues[-1]
cond_number = lambda_max / lambda_min

# ── Calibration de sigma² ────────────────────────────────
dists_sq = np.array([
    (e - e_bar) @ Sigma_inv @ (e - e_bar)
    for e in embeddings
])
sigma2 = float(np.median(dists_sq) / 2)

# ── Comparaison cosinus vs Mahalanobis ───────────────────
y1 = embeddings[0]
y2 = embeddings[1]   # paire proche
y3 = embeddings[26]  # paire lointaine

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def mahalanobis(a, b, Sinv):
    d = a - b
    return float(np.sqrt(d @ Sinv @ d))

def R_maha(a, b, Sinv, s2):
    dm = mahalanobis(a, b, Sinv)
    return float(np.exp(-dm**2 / (2 * s2)))

cos_close   = cosine(y1, y2)
cos_far     = cosine(y1, y3)
dM_close    = mahalanobis(y1, y2, Sigma_inv)
dM_far      = mahalanobis(y1, y3, Sigma_inv)
Rm_close    = R_maha(y1, y2, Sigma_inv, sigma2)
Rm_far      = R_maha(y1, y3, Sigma_inv, sigma2)

# ── Adaptation en ligne des poids ────────────────────────
def project_simplex(v):
    """Projection sur le simplexe Δ^(n-1)."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho  = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0)

def adapt_weights(w, rewards_val, alpha=1e-4):
    """Mise à jour des poids via descente de gradient projetée."""
    grad  = -np.mean(rewards_val, axis=0)
    w_new = w - alpha * grad
    return project_simplex(w_new)

np.random.seed(0)
w       = np.array([0.25, 0.50, 0.15, 0.10])
history = [w.copy()]
K       = 100

for step in range(10):
    R_format    = np.random.binomial(1, 0.95, 50).astype(float)
    R_accuracy  = np.random.binomial(1, 0.65, 50).astype(float)
    R_semantic  = np.random.uniform(0.50, 0.90, 50)
    R_confidence= np.random.uniform(0.60, 0.85, 50)
    rewards_val = np.stack(
        [R_format, R_accuracy, R_semantic, R_confidence], axis=1)
    w = adapt_weights(w, rewards_val)
    history.append(w.copy())

# ── Affichage ─────────────────────────────────────────────
SEP = "=" * 64

print(f"\n{SEP}")
print("Σ_hat (matrice de covariance empirique)")
print(SEP)
for row in Sigma_hat:
    print("  " + "  ".join(f"{v:+.4f}" for v in row))

print(f"\n{SEP}")
print("Σ_λ = Σ_hat + 0.001·I (matrice régularisée)")
print(SEP)
for row in Sigma_lambda:
    print("  " + "  ".join(f"{v:+.4f}" for v in row))

print(f"\n{SEP}")
print("Σ_λ^{-1} (matrice inverse)")
print(SEP)
for row in Sigma_inv:
    print("  " + "  ".join(f"{v:+.4f}" for v in row))

print(f"\n{SEP}")
print("Valeurs propres de Σ_λ")
print(SEP)
for k, ev in enumerate(eigenvalues):
    print(f"  λ_{k+1} = {ev:.6f}   →   1/λ_{k+1} = {1/ev:.4f}")
print(f"  λ_min = {lambda_min:.6f}  |  λ_max = {lambda_max:.6f}")
print(f"  Nombre de condition = {cond_number:.2f}")

print(f"\n{SEP}")
print("Cosinus vs Mahalanobis")
print(SEP)
print(f"  Paire proche   : cos={cos_close:.6f}  dM={dM_close:.6f}  R_Maha={Rm_close:.6f}")
print(f"  Paire lointaine: cos={cos_far:.6f}  dM={dM_far:.6f}  R_Maha={Rm_far:.6f}")
print(f"  Ratio cosinus  = {cos_close/cos_far:.4f}  (peu discriminant)")
print(f"  Ratio R_Maha   = {Rm_close/Rm_far:.4f}  (plus discriminant)")

print(f"\n{SEP}")
print("Évolution des poids (10 mises à jour × 100 steps)")
print(SEP)
print(f"  {'Step':>6}  {'w_format':>10}  {'w_acc':>10}  "
      f"{'w_sem':>10}  {'w_conf':>10}  {'Σwi':>10}")
for i, ww in enumerate(history):
    print(f"  {i*K:>6}  {ww[0]:>10.6f}  {ww[1]:>10.6f}  "
          f"{ww[2]:>10.6f}  {ww[3]:>10.6f}  {sum(ww):>10.6f}")

# ── Sauvegarde JSON ──────────────────────────────────────
os.makedirs("results", exist_ok=True)
output = {
    "parametres": {"N": N, "d": d, "lambda": lam, "seed": 42},
    "Sigma_hat":      Sigma_hat.tolist(),
    "Sigma_lambda":   Sigma_lambda.tolist(),
    "Sigma_inv":      Sigma_inv.tolist(),
    "verification_residual": float(residual),
    "eigenvalues":    eigenvalues,
    "lambda_min":     lambda_min,
    "lambda_max":     lambda_max,
    "condition_number": cond_number,
    "sigma2_calibre": sigma2,
    "comparaison": {
        "cos_proche":   cos_close,
        "cos_lointaine": cos_far,
        "dM_proche":    dM_close,
        "dM_lointaine": dM_far,
        "R_maha_proche":    Rm_close,
        "R_maha_lointaine": Rm_far,
    },
    "weights_history": [ww.tolist() for ww in history],
}
with open("results/matrices_results.json", "w") as f:
    json.dump(output, f, indent=2)

print(f"\n✓ Résultats sauvegardés dans results/matrices_results.json")