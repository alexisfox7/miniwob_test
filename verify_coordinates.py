"""Verify the entire coordinate flow is correct."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob
from PIL import Image, ImageDraw, ImageFont
import io

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

print("=" * 70)
print("VERIFYING COORDINATE FLOW")
print("=" * 70)

# Step 1: Get the screenshot the agent sees
screenshot_array = obs["screenshot"]
print(f"\n1. Environment screenshot (numpy array):")
print(f"   Shape: {screenshot_array.shape}")
height, width = screenshot_array.shape[:2]
print(f"   Dimensions: {width}x{height}")

# Convert to PIL image (what agent sees)
img = Image.fromarray(screenshot_array)
img_width, img_height = img.size
print(f"   PIL image: {img_width}x{img_height}")

# Step 2: Get button locations from DOM
print(f"\n2. Button locations in DOM:")
if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page
    buttons = page.query_selector_all('button')
    for btn in buttons:
        text = btn.inner_text()
        box = btn.bounding_box()
        bid = btn.get_attribute('bid')
        if box:
            center_x = box['x'] + box['width'] / 2
            center_y = box['y'] + box['height'] / 2
            print(f"   Button '{text}' (bid={bid}):")
            print(f"     Box: x={box['x']:.1f}, y={box['y']:.1f}, w={box['width']:.1f}, h={box['height']:.1f}")
            print(f"     Center: ({center_x:.1f}, {center_y:.1f})")

            # What coordinate should model output to click this?
            if text == "no":
                model_x = int((center_x / width) * 999)
                model_y = int((center_y / height) * 999)
                print(f"     Model should output: [{model_x}, {model_y}] (in 0-999 range)")
                print(f"     Which converts back to: ({int((model_x/999)*width)}, {int((model_y/999)*height)})")

# Step 3: What agent actually outputs
print(f"\n3. What agent outputs:")
agent_output = [64, 330]  # From logs
print(f"   Agent coordinate (0-999 range): {agent_output}")

# Step 4: Convert to screen pixels
x_screen = int((agent_output[0] / 999.0) * width)
y_screen = int((agent_output[1] / 999.0) * height)
print(f"   Converted to screen pixels: ({x_screen}, {y_screen})")
print(f"   Using screen dimensions: {width}x{height}")

# Step 5: Check which element is at that location
print(f"\n4. Which element is at ({x_screen}, {y_screen})?")
elements = page.query_selector_all('[bid]')
for elem in elements:
    box = elem.bounding_box()
    if box and (box['x'] <= x_screen <= box['x'] + box['width'] and
                box['y'] <= y_screen <= box['y'] + box['height']):
        bid = elem.get_attribute('bid')
        try:
            tag = elem.evaluate('el => el.tagName')
            text = elem.evaluate('el => el.textContent').strip()[:30]
            area = box['width'] * box['height']
            print(f"   bid={bid} <{tag}> '{text}' (area={area:.0f}px²)")
        except:
            pass

# Step 6: Visualize on the image
print(f"\n5. Creating visualization...")
draw = ImageDraw.Draw(img)

# Draw button boxes
for btn in buttons:
    box = btn.bounding_box()
    text = btn.inner_text()
    if box:
        # Draw rectangle
        color = 'green' if text == 'no' else 'blue'
        draw.rectangle([box['x'], box['y'],
                       box['x'] + box['width'],
                       box['y'] + box['height']],
                      outline=color, width=2)
        # Draw center
        center_x = box['x'] + box['width'] / 2
        center_y = box['y'] + box['height'] / 2
        r = 3
        draw.ellipse([center_x-r, center_y-r, center_x+r, center_y+r], fill=color)

# Draw where agent is clicking
r = 10
draw.ellipse([x_screen-r, y_screen-r, x_screen+r, y_screen+r],
            outline='red', width=3)
draw.line([x_screen-15, y_screen, x_screen+15, y_screen], fill='red', width=2)
draw.line([x_screen, y_screen-15, x_screen, y_screen+15], fill='red', width=2)

img.save("coordinate_verification.png")
print(f"   Saved coordinate_verification.png")
print(f"   - Green box = 'no' button (target)")
print(f"   - Red crosshair = where agent is clicking")

print("\n" + "=" * 70)
print("CONCLUSION:")
print("=" * 70)
no_button_center = (17.4, 74.2)  # From earlier
print(f"'no' button center: {no_button_center}")
print(f"Agent clicking at: ({x_screen}, {y_screen})")
distance = ((x_screen - no_button_center[0])**2 + (y_screen - no_button_center[1])**2)**0.5
print(f"Distance from target: {distance:.1f} pixels")

if distance > 20:
    print("\n⚠️  ISSUE: Model is pointing at wrong location (model grounding issue)")
else:
    print("\n✓ Coordinates are close enough (coordinate conversion works)")

env.close()
