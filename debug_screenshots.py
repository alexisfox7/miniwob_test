"""Quick script to save screenshots and see what the agent is clicking on."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
from PIL import Image
import numpy as np

# Import browsergym to register environments
import browsergym.miniwob

env = gym.make("browsergym/miniwob.click-button", headless=True)

# Reset and get initial observation
obs, info = env.reset(seed=0)

# Save screenshot
screenshot = obs["screenshot"]
img = Image.fromarray(screenshot)
img.save("screenshot_initial.png")
print(f"Screenshot saved! Shape: {screenshot.shape}")
print(f"Goal: {obs['goal']}")
print(f"Available keys in obs: {list(obs.keys())}")

# Try to click at (22, 69)
action = "click(22, 69)"
print(f"\nExecuting: {action}")
obs, reward, terminated, truncated, info = env.step(action)
print(f"Reward: {reward}, Done: {terminated or truncated}")

# Save screenshot after click
screenshot = obs["screenshot"]
img = Image.fromarray(screenshot)
img.save("screenshot_after_click.png")

env.close()
print("\nScreenshots saved! Check screenshot_initial.png and screenshot_after_click.png")
