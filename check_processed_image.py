"""Check if the processed image matches the original."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob
from PIL import Image, ImageDraw
import io
import base64
from mm_agents.utils.qwen_vl_utils import smart_resize

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

# Get original screenshot
screenshot_array = obs["screenshot"]
original_img = Image.fromarray(screenshot_array)
orig_width, orig_height = original_img.size
print(f"Original screenshot: {orig_width}x{orig_height}")

# Convert to bytes like the wrapper does
buffer = io.BytesIO()
original_img.save(buffer, format="PNG")
screenshot_bytes = buffer.getvalue()

# Process it like the agent does (from qwen3vl_agent.py process_image function)
image = Image.open(io.BytesIO(screenshot_bytes))
width, height = image.size

resized_height, resized_width = smart_resize(
    height=height,
    width=width,
    factor=32,
    max_pixels=16 * 16 * 4 * 12800,
)

processed_img = image.resize((resized_width, resized_height))
print(f"Processed image (what model sees): {resized_width}x{resized_height}")

# Save both for comparison
original_img.save("original_screenshot.png")
processed_img.save("processed_screenshot.png")

# Check if aspect ratio is preserved
orig_aspect = orig_width / orig_height
proc_aspect = resized_width / resized_height
print(f"\nAspect ratios:")
print(f"  Original: {orig_aspect:.4f}")
print(f"  Processed: {proc_aspect:.4f}")
print(f"  Difference: {abs(orig_aspect - proc_aspect):.4f}")

# Check scaling factors
x_scale = resized_width / orig_width
y_scale = resized_height / orig_height
print(f"\nScaling factors:")
print(f"  X scale: {x_scale:.4f}")
print(f"  Y scale: {y_scale:.4f}")
print(f"  Same? {abs(x_scale - y_scale) < 0.001}")

# Now check: where is the button in the processed image?
if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page
    buttons = page.query_selector_all('button')
    for btn in buttons:
        text = btn.inner_text()
        if text == "no":
            box = btn.bounding_box()
            # Button location in original
            orig_center_x = box['x'] + box['width'] / 2
            orig_center_y = box['y'] + box['height'] / 2

            # Where it should be in processed image
            proc_center_x = orig_center_x * x_scale
            proc_center_y = orig_center_y * y_scale

            # What model should output (in 0-999 range)
            # Model sees processed image, so use processed dimensions
            model_x_from_processed = int((proc_center_x / resized_width) * 999)
            model_y_from_processed = int((proc_center_y / resized_height) * 999)

            print(f"\n'no' button analysis:")
            print(f"  Original image center: ({orig_center_x:.1f}, {orig_center_y:.1f})")
            print(f"  Processed image center: ({proc_center_x:.1f}, {proc_center_y:.1f})")
            print(f"  Model should output: [{model_x_from_processed}, {model_y_from_processed}]")

            # What does this convert to on original screen?
            converted_x = int((model_x_from_processed / 999.0) * orig_width)
            converted_y = int((model_y_from_processed / 999.0) * orig_height)
            print(f"  Converts back to original: ({converted_x}, {converted_y})")
            print(f"  Distance from button: {((converted_x-orig_center_x)**2 + (converted_y-orig_center_y)**2)**0.5:.1f}px")

print(f"\n✓ Images saved: original_screenshot.png, processed_screenshot.png")

env.close()
