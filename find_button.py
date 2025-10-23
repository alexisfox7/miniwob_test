"""Find where the button actually is by trying many locations."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob

env = gym.make("browsergym/miniwob.click-button", headless=True)

# Try a grid of locations
print("Trying grid of locations to find the button...")
for y in range(50, 150, 10):
    for x in range(10, 60, 5):
        env.reset(seed=0)
        action_str = f"click({x}, {y})"
        obs, reward, terminated, truncated, info = env.step(action_str)
        if reward > 0:
            print(f"✓ SUCCESS at ({x}, {y})! Reward: {reward}")
        elif reward < 0:
            print(f"✗ FAIL at ({x}, {y}), reward: {reward}")

env.close()
