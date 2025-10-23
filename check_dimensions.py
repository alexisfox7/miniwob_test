"""Check the different screenshot sources and their dimensions."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
from PIL import Image
import browsergym.miniwob
import io
import numpy as np

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

print(f"Goal: {obs['goal']}")
print()

# Check obs["screenshot"] - numpy array
if "screenshot" in obs:
    screenshot_array = obs["screenshot"]
    print(f"obs['screenshot'] type: {type(screenshot_array)}")
    print(f"obs['screenshot'] shape: {screenshot_array.shape}")
    if len(screenshot_array.shape) == 3:
        height, width, channels = screenshot_array.shape
        print(f"obs['screenshot'] dimensions: {width}x{height}")
print()

# Check page.screenshot() - bytes
if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page
    if page is not None:
        screenshot_bytes = page.screenshot()
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size
        print(f"page.screenshot() dimensions: {width}x{height}")
print()

# The question is: which coordinate system does the environment's click() action use?
# Let's test by trying to click using coordinates from the debug_coords.py that worked

print("Testing which coordinate system the env uses:")
print()

# From debug_coords.py line 61, this worked:
test_click = "click(25, 111)"
print(f"Trying: {test_click} (from debug_coords.py)")
env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(test_click)
print(f"Reward: {reward}, Done: {terminated or truncated}")

env.close()
