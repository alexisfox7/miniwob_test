"""Debug why the correct click location is selecting the wrong bid."""
import os
os.environ["MINIWOB_URL"] = "file:///Users/alexisfox/miniwob_test/miniwob-plusplus/miniwob/html/miniwob/"

import gymnasium as gym
import browsergym.miniwob

env = gym.make("browsergym/miniwob.click-button", headless=True)
obs, info = env.reset(seed=0)

# The actual click location from the model
click_x, click_y = 28, 106

print(f"Analyzing click at ({click_x}, {click_y})")
print()

if hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'page'):
    page = env.unwrapped.page

    # Get all elements
    elements = page.query_selector_all('[bid]')

    print("Elements containing this point:")
    containing_elements = []

    for elem in elements:
        box = elem.bounding_box()
        if box is None:
            continue

        # Check if point is inside
        if (box['x'] <= click_x <= box['x'] + box['width'] and
            box['y'] <= click_y <= box['y'] + box['height']):

            bid = elem.get_attribute('bid')
            try:
                tag = elem.evaluate('el => el.tagName')
                text = elem.evaluate('el => el.textContent').strip()[:30]
                area = box['width'] * box['height']

                containing_elements.append({
                    'bid': bid,
                    'tag': tag,
                    'text': text,
                    'area': area,
                    'box': box
                })

                print(f"  bid={bid} <{tag}> '{text}'")
                print(f"    Box: x={box['x']:.1f}, y={box['y']:.1f}, w={box['width']:.1f}, h={box['height']:.1f}")
                print(f"    Area: {area:.0f}px²")
                print()
            except:
                pass

    # Sort by area (smallest first)
    containing_elements.sort(key=lambda e: e['area'])

    print("Sorted by area (smallest = most specific):")
    for elem in containing_elements:
        print(f"  bid={elem['bid']}: {elem['area']:.0f}px² - '{elem['text']}'")

    if containing_elements:
        smallest = containing_elements[0]
        print(f"\n✓ Smallest element: bid={smallest['bid']} ('{smallest['text']}')")

        # Test clicking it
        action = f'click("{smallest["bid"]}")'
        env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  Clicking bid={smallest['bid']}: reward={reward}")

env.close()
