"""Debug to see where the button actually is in the screenshot."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
from PIL import Image, ImageDraw
import browsergym.miniwob
import io

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

print(f"Goal: {obs['goal']}")

# Get screenshot like the wrapper does
if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page
    if page is not None:
        screenshot_bytes = page.screenshot()
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size
        print(f"Screenshot from page.screenshot(): {width}x{height}")

        # Mark where we're trying to click (22, 68)
        draw = ImageDraw.Draw(img)
        click_x, click_y = 22, 68
        radius = 10
        draw.ellipse([click_x-radius, click_y-radius,
                      click_x+radius, click_y+radius],
                     outline='red', width=3)

        # Save it
        img.save("debug_button_location.png")
        print(f"Saved debug_button_location.png with red circle at ({click_x}, {click_y})")

        # Now try clicking at various locations to find where button actually is
        test_locations = [
            (22, 68),   # What we calculated
            (25, 70),
            (30, 70),
            (25, 75),
            (25, 80),
            (20, 70),
        ]

        print("\nTrying different click locations:")
        for x, y in test_locations:
            env.reset(seed=0)
            action_str = f"click({x}, {y})"
            print(f"\nTrying: {action_str}")
            obs, reward, terminated, truncated, info = env.step(action_str)
            print(f"  Reward: {reward}, Done: {terminated or truncated}")
            if reward > 0:
                print(f"  ✓ SUCCESS at ({x}, {y})!")
                break

env.close()
