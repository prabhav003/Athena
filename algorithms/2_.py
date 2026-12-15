
import numpy as np

# Rows represent Player 1's strategies
# Columns represent Player 2's strategies

# First payoff: Player 1
player1 = np.array([
    [10, 0],
    [15, 5]
])

# Second payoff: Player 2
player2 = np.array([
    [10, 15],
    [0, 5]
])

strategies = ["Cooperate", "Defect"]


# Best responses for Player 1
p1_best = player1 == player1.max(axis=0, keepdims=True)

# Best responses for Player 2
p2_best = player2 == player2.max(axis=1, keepdims=True)

print("Player 1 best responses:")
print(p1_best)

print("\nPlayer 2 best responses:")
print(p2_best)


# Both players must be playing best responses
nash_equilibria = p1_best & p2_best

for i, j in np.argwhere(nash_equilibria):

    print(
        "Nash Equilibrium:",
        strategies[i],
        strategies[j]
    )

    print(
        "Payoffs:",
        player1[i, j],
        player2[i, j]
    )




player1 = np.array([
    [5, 0],
    [0, 5]
])

player2 = np.array([
    [5, 0],
    [0, 5]
])

p1_best = player1 == player1.max(axis=0, keepdims=True)
p2_best = player2 == player2.max(axis=1, keepdims=True)

nash_equilibria = p1_best & p2_best

for i, j in np.argwhere(nash_equilibria):
    print(strategies[i], strategies[j])

