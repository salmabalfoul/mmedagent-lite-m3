"""
Simulation de convergence : reward fixe vs adaptatif
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from rl.reward_online import adapt_weights

# Paramètres
N_STEPS = 10
BATCH_SIZE = 50
ALPHA = 1e-4
SEED = 42

np.random.seed(SEED)

# Simulation
w_adapt = np.array([0.25, 0.50, 0.15, 0.10])
history_adapt = [w_adapt.copy()]
reward_history = []

print("=" * 60)
print("Simulation : Adaptation des poids - M3 MMedAgent-Lite")
print("=" * 60)

for step in range(N_STEPS):
    R_format = np.random.binomial(1, 0.95, BATCH_SIZE)
    R_accuracy = np.random.binomial(1, 0.65, BATCH_SIZE)
    R_semantic = np.random.uniform(0.5, 0.9, BATCH_SIZE)
    R_confiance = np.random.uniform(0.6, 0.85, BATCH_SIZE)
    
    rewards_val = np.stack([R_format, R_accuracy, R_semantic, R_confiance], axis=1)
    
    avg_reward = np.mean(np.dot(w_adapt, rewards_val.T))
    reward_history.append(avg_reward)
    
    w_adapt = adapt_weights(w_adapt, rewards_val, alpha=ALPHA)
    history_adapt.append(w_adapt.copy())
    
    print(f"Step {(step+1)*100:4d}: w = [{w_adapt[0]:.4f}, {w_adapt[1]:.4f}, {w_adapt[2]:.4f}, {w_adapt[3]:.4f}]")
    print(f"         Reward moyen = {avg_reward:.4f}")

print("\n" + "=" * 60)
print(f"Poids initiaux : [0.2500, 0.5000, 0.1500, 0.1000]")
print(f"Poids finaux    : [{w_adapt[0]:.4f}, {w_adapt[1]:.4f}, {w_adapt[2]:.4f}, {w_adapt[3]:.4f}]")
print("=" * 60)

# Graphique
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

history_adapt = np.array(history_adapt)
steps = np.arange(len(history_adapt)) * 100
labels = ['w_format', 'w_accuracy', 'w_semantic', 'w_confidence']

for i, label in enumerate(labels):
    axes[0].plot(steps, history_adapt[:, i], marker='o', label=label, linewidth=2)
axes[0].set_xlabel('Steps')
axes[0].set_ylabel('Poids w_i')
axes[0].set_title('Évolution des poids adaptatifs')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(0, 1)

axes[1].plot(steps[:-1], reward_history, marker='s', color='green', linewidth=2)
axes[1].set_xlabel('Steps')
axes[1].set_ylabel('Récompense moyenne')
axes[1].set_title('Convergence de la récompense')
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
# Créer le dossier results s'il n'existe pas
output_dir = Path(__file__).parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)  # ← modifié
output_path = output_dir / "convergence_plot.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\nGraphique sauvegardé : {output_path}")

plt.show()