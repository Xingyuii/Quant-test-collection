import random

def simulate_flips():
    count = 0
    consecutive_heads = 0
    while consecutive_heads < 3:
        count += 1
        if random.random() < 0.7:
            consecutive_heads += 1
        else:
            consecutive_heads = 0
    return count

num_trials = 1000000
total_flips = 0
for _ in range(num_trials):
    total_flips += simulate_flips()

expected_flips = total_flips / num_trials
print(f"Estimated expected flips (Monte Carlo): {expected_flips}")