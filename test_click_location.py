"""Test if clicking at (31, 106) works."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

print(f"Goal: {obs['goal']}")
print(f"Screenshot shape: {obs['screenshot'].shape}")

# Test the exact click from our agent
test_click = "click(31, 106)"
print(f"\nTrying: {test_click}")
obs, reward, terminated, truncated, info = env.step(test_click)
print(f"Reward: {reward}, Done: {terminated or truncated}")

if reward <= 0:
    # Try nearby locations
    print("\nTrying nearby locations:")
    for y_offset in [-10, -5, 0, 5, 10, 15, 20]:
        for x_offset in [-5, 0, 5]:
            env.reset(seed=0)
            x, y = 31 + x_offset, 106 + y_offset
            action_str = f"click({x}, {y})"
            obs, reward, terminated, truncated, info = env.step(action_str)
            if reward > 0:
                print(f"  ✓ SUCCESS at ({x}, {y})! Reward: {reward}")

env.close()
