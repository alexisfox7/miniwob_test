"""Debug ascending-numbers task to see what elements exist."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob
from PIL import Image, ImageDraw

env = gym.make("browsergym/miniwob.ascending-numbers", headless=False)
obs, info = env.reset(seed=0)

print(f"Goal: {obs['goal']}")
print(f"Screenshot shape: {obs['screenshot'].shape}")

# Get screenshot dimensions
screenshot_array = obs["screenshot"]
img = Image.fromarray(screenshot_array)
width, height = img.size
print(f"Screenshot size: {width}x{height}")

if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page

    # Get viewport
    viewport = page.viewport_size
    print(f"Viewport: {viewport['width']}x{viewport['height']}")

    # Get all elements
    elements = page.query_selector_all('[bid]')

    print(f"\nAll elements with bid:")
    for elem in elements:
        bid = elem.get_attribute('bid')
        box = elem.bounding_box()
        if box:
            try:
                tag = elem.evaluate('el => el.tagName')
                text = elem.evaluate('el => el.textContent').strip()[:50]
                area = box['width'] * box['height']
                print(f"  bid={bid} <{tag}>: '{text}'")
                print(f"    DOM box: x={box['x']:.1f}, y={box['y']:.1f}, w={box['width']:.1f}, h={box['height']:.1f}, area={area:.0f}px²")

                # Show in screenshot coords
                scale_x = width / viewport['width']
                scale_y = height / viewport['height']
                ss_x = box['x'] * scale_x
                ss_y = box['y'] * scale_y
                ss_w = box['width'] * scale_x
                ss_h = box['height'] * scale_y
                print(f"    Screenshot box: x={ss_x:.1f}, y={ss_y:.1f}, w={ss_w:.1f}, h={ss_h:.1f}")
            except:
                pass

    # Look specifically for buttons or spans with numbers
    print(f"\nSearching for number elements:")
    for selector in ['button', 'span', 'div.number', '[class*="num"]']:
        try:
            nums = page.query_selector_all(selector)
            if nums:
                print(f"\n  Found {len(nums)} elements with selector '{selector}':")
                for num in nums[:10]:  # Limit to first 10
                    try:
                        text = num.inner_text()
                        bid = num.get_attribute('bid')
                        box = num.bounding_box()
                        if box:
                            print(f"    Text: '{text}', bid={bid}, box={box}")
                    except:
                        pass
        except:
            pass

input("Press Enter to close...")
env.close()
