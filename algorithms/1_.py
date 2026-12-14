# Multi-Armed Bandit Problem

# We have five machines with the following hidden probabilities:

# [0.1,\ 0.3,\ 0.5,\ 0.7,\ 0.9]


import numpy as np

# Environment
true_probabilities = [0.1, 0.8, 0.5, 0.7, 0.7]

n_arms = len(true_probabilities)
n_rounds = 1000
epsilon = 0.1

# Algorithm's knowledge
counts = np.zeros(n_arms)
estimated_rewards = np.zeros(n_arms)

# Experiment history
rewards_history = []
actions_history = []

for t in range(n_rounds):

    # Initially try every arm once
    if t < n_arms:
        arm = t

    else:
        # Explore or exploit
        if np.random.random() < epsilon:

            # Exploration
            arm = np.random.randint(n_arms)

        else:

            # Exploitation with random tie-breaking
            best_arms = np.flatnonzero(
                estimated_rewards == estimated_rewards.max()
            )

            arm = np.random.choice(best_arms)

    # Pull the selected arm
    reward = np.random.binomial(
        1, true_probabilities[arm]
    )

    # Update selection count
    counts[arm] += 1

    # Update estimated reward
    estimated_rewards[arm] += (
        reward - estimated_rewards[arm]
    ) / counts[arm]

    # Store observations
    rewards_history.append(reward)
    actions_history.append(arm)


print("Arm selection counts:", counts)
print("Estimated rewards:", estimated_rewards)
print("True probabilities:", true_probabilities)

print("Total reward:", sum(rewards_history))




import matplotlib.pyplot as plt

arms = np.arange(n_arms)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Selection frequency
axes[0].bar(arms, counts)
axes[0].set_title("Number of Times Each Arm Was Selected")
axes[0].set_xlabel("Arm")
axes[0].set_ylabel("Selections")

# Estimated vs actual reward
width = 0.35

axes[1].bar(
    arms - width/2,
    true_probabilities,
    width,
    label="Actual"
)

axes[1].bar(
    arms + width/2,
    estimated_rewards,
    width,
    label="Estimated"
)

axes[1].set_title("Actual vs Estimated Probabilities")
axes[1].set_xlabel("Arm")
axes[1].set_ylabel("Winning Probability")
axes[1].legend()

plt.tight_layout()
plt.show()
