"""Debug coordinate conversion to understand the issue."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
from PIL import Image, ImageDraw
import browsergym.miniwob

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

screenshot = obs["screenshot"]
img = Image.fromarray(screenshot)
height, width = screenshot.shape[:2]

print(f"Screenshot dimensions: width={width}, height={height}")
print(f"Goal: {obs['goal']}")

# The agent sees a processed image and outputs coordinates
# Let's simulate what coordinates the agent might output
# Agent outputs in relative coordinates [0-999]

# From the logs, agent said: coordinate [69, 324]
agent_coords_relative = [69, 324]
print(f"\nAgent output (relative 0-999): {agent_coords_relative}")

# Convert using the same logic as qwen3vl_agent
# relative: scale from 0..999 grid
x_scale = width / 999
y_scale = height / 999
converted_x = int(agent_coords_relative[0] * x_scale)
converted_y = int(agent_coords_relative[1] * y_scale)

print(f"Converted to pixels: ({converted_x}, {converted_y})")

# Draw a red circle where we would click
draw = ImageDraw.Draw(img)
radius = 10
draw.ellipse([converted_x-radius, converted_y-radius,
              converted_x+radius, converted_y+radius],
             outline='red', width=3)

# Also mark the actual click from logs (22, 69)
log_x, log_y = 22, 69
draw.ellipse([log_x-radius, log_y-radius,
              log_x+radius, log_y+radius],
             outline='blue', width=3)

# Save annotated image
img.save("debug_coordinates.png")
print(f"\nSaved debug_coordinates.png")
print(f"  Red circle = where we should click: ({converted_x}, {converted_y})")
print(f"  Blue circle = where we actually clicked (from logs): ({log_x}, {log_y})")

# Now let's try clicking at the correct location (estimate: around y=111 for "no" button)
# The "no" button appears to be at roughly (25, 111)
print(f"\n--- Testing click at estimated button location ---")
estimated_button = "click(25, 111)"
print(f"Trying: {estimated_button}")
obs, reward, terminated, truncated, info = env.step(estimated_button)
print(f"Reward: {reward}, Done: {terminated or truncated}")

env.close()
