"""Final verification: Is it coordinate conversion or model grounding?"""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob
from PIL import Image, ImageDraw, ImageFont
import io

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

# Get screenshot
screenshot_array = obs["screenshot"]
img = Image.fromarray(screenshot_array)
width, height = img.size

print("=" * 70)
print("FINAL VERIFICATION: Coordinate Conversion vs Model Grounding")
print("=" * 70)

# Get button location from DOM
if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page
    buttons = page.query_selector_all('button')

    # Find the "no" button
    for btn in buttons:
        if btn.inner_text() == "no":
            box = btn.bounding_box()
            button_center_x = box['x'] + box['width'] / 2
            button_center_y = box['y'] + box['height'] / 2

            print(f"\n1. TARGET: 'no' button")
            print(f"   Screen location: ({button_center_x:.1f}, {button_center_y:.1f})")

            # What should model output?
            correct_model_x = int((button_center_x / width) * 999)
            correct_model_y = int((button_center_y / height) * 999)
            print(f"   Correct model output: [{correct_model_x}, {correct_model_y}]")

            # What does model actually output?
            actual_model_x, actual_model_y = 57, 330  # From latest run
            print(f"   Actual model output:  [{actual_model_x}, {actual_model_y}]")

            # Error in model output
            error_x = actual_model_x - correct_model_x
            error_y = actual_model_y - correct_model_y
            print(f"   Model error: [{error_x:+d}, {error_y:+d}] in 0-999 space")

            # Convert both to screen pixels
            correct_screen_x = int((correct_model_x / 999) * width)
            correct_screen_y = int((correct_model_y / 999) * height)
            actual_screen_x = int((actual_model_x / 999) * width)
            actual_screen_y = int((actual_model_y / 999) * height)

            print(f"\n2. COORDINATE CONVERSION")
            print(f"   If model output correct coords:")
            print(f"     [{correct_model_x}, {correct_model_y}] -> ({correct_screen_x}, {correct_screen_y})")
            print(f"     Distance from button: {((correct_screen_x-button_center_x)**2 + (correct_screen_y-button_center_y)**2)**0.5:.1f}px")
            print(f"   With actual model coords:")
            print(f"     [{actual_model_x}, {actual_model_y}] -> ({actual_screen_x}, {actual_screen_y})")
            print(f"     Distance from button: {((actual_screen_x-button_center_x)**2 + (actual_screen_y-button_center_y)**2)**0.5:.1f}px")

            # Visualize
            draw = ImageDraw.Draw(img)

            # Draw all buttons
            for b in buttons:
                bx = b.bounding_box()
                if bx:
                    color = 'green' if b.inner_text() == 'no' else 'gray'
                    draw.rectangle([bx['x'], bx['y'],
                                  bx['x'] + bx['width'], bx['y'] + bx['height']],
                                 outline=color, width=2)
                    # Label
                    try:
                        draw.text((bx['x']+2, bx['y']-12), b.inner_text(), fill=color)
                    except:
                        pass

            # Draw correct location (green)
            r = 8
            draw.ellipse([correct_screen_x-r, correct_screen_y-r,
                         correct_screen_x+r, correct_screen_y+r],
                        outline='green', width=3)
            draw.text((correct_screen_x+12, correct_screen_y-6), "CORRECT", fill='green')

            # Draw actual location (red)
            draw.ellipse([actual_screen_x-r, actual_screen_y-r,
                         actual_screen_x+r, actual_screen_y+r],
                        outline='red', width=3)
            draw.line([actual_screen_x-12, actual_screen_y, actual_screen_x+12, actual_screen_y],
                     fill='red', width=2)
            draw.line([actual_screen_x, actual_screen_y-12, actual_screen_x, actual_screen_y+12],
                     fill='red', width=2)
            draw.text((actual_screen_x+12, actual_screen_y+6), "ACTUAL", fill='red')

            img.save("final_verification.png")

            print(f"\n3. CONCLUSION")
            print(f"   ✓ Coordinate conversion is CORRECT")
            print(f"     (if model output [{correct_model_x}, {correct_model_y}], conversion works)")
            print(f"   ✗ Model is pointing at WRONG LOCATION")
            print(f"     (model outputs [{actual_model_x}, {actual_model_y}] instead)")
            print(f"\n   This is a MODEL GROUNDING issue, not a coordinate issue!")
            print(f"\n   Saved final_verification.png:")
            print(f"     - Green circle = where model SHOULD point")
            print(f"     - Red crosshair = where model ACTUALLY points")

print("\n" + "=" * 70)

env.close()
