"""Analyze the debug logs to understand coordinate behavior."""

import json

print("=" * 80)
print("ANALYZING DEBUG LOGS - COORDINATE PATTERN")
print("=" * 80)

# Read several steps
steps_to_check = [2, 3, 4, 5, 6, 7, 8]
coords_by_step = {}

for step in steps_to_check:
    try:
        with open(f'debug_logs/step_{step:03d}_response.json', 'r') as f:
            data = json.load(f)
            coords = data.get('original_coords', [])
            coords_by_step[step] = coords
    except FileNotFoundError:
        break

print("\nCOORDINATE HISTORY:")
print("-" * 80)
for step, coords in coords_by_step.items():
    print(f"Step {step}: {coords}")

print("\n" + "=" * 80)
print("ANALYSIS:")
print("=" * 80)

# Check if coordinates are repeating
unique_coords = set(str(c) for c in coords_by_step.values())
print(f"\nTotal steps checked: {len(coords_by_step)}")
print(f"Unique coordinate outputs: {len(unique_coords)}")

if len(unique_coords) == 1:
    print("\n⚠️  MODEL IS STUCK - All coordinates are IDENTICAL!")
    print(f"   Repeating: {list(coords_by_step.values())[0]}")
elif len(unique_coords) < len(coords_by_step) / 2:
    print("\n⚠️  MODEL IS MOSTLY REPEATING - Low coordinate diversity")
else:
    print("\n✓ Model is generating varied coordinates")

# Parse the actual coordinate values
print("\n" + "=" * 80)
print("COORDINATE VALUES:")
print("=" * 80)

for step, coords in coords_by_step.items():
    if coords:
        coord_str = coords[0]  # e.g., "coord[884, 418]"
        # Extract numbers
        import re
        match = re.search(r'\[(\d+),\s*(\d+)\]', coord_str)
        if match:
            x, y = int(match.group(1)), int(match.group(2))

            # Convert to screen coordinates
            screen_width, screen_height = 160, 210
            screen_x = round((x / 999.0) * screen_width)
            screen_y = round((y / 999.0) * screen_height)

            print(f"Step {step}:")
            print(f"  Model: [{x:3d}, {y:3d}] → Screen: ({screen_x:3d}, {screen_y:3d})")
            print(f"  Position: {x/999*100:5.1f}% across, {y/999*100:5.1f}% down")

# Read a response to see the thought
print("\n" + "=" * 80)
print("SAMPLE THOUGHTS (checking if model knows it's repeating):")
print("=" * 80)

for step in [2, 3, 4]:
    try:
        with open(f'debug_logs/step_{step:03d}_response.json', 'r') as f:
            data = json.load(f)
            response = data.get('raw_response', '')
            # Extract thought section
            if '## Thought:' in response:
                thought_start = response.index('## Thought:') + len('## Thought:')
                thought_end = response.index('## Action:') if '## Action:' in response else len(response)
                thought = response[thought_start:thought_end].strip()
                print(f"\nStep {step} Thought:")
                print(f"  {thought[:150]}...")
    except:
        pass

print("\n" + "=" * 80)
print("KEY FINDING:")
print("=" * 80)

if len(unique_coords) == 1:
    print("""
The model is outputting IDENTICAL coordinates despite saying it will "adjust."

This means:
1. Coordinate conversion is working (same input → same output ✓)
2. The MODEL is the problem (not generating varied coords)
3. Model says "adjusting" but doesn't actually adjust

The thought says: "adjusting the coordinates slightly"
But the output is: EXACTLY THE SAME [884, 418]

This is a MODEL BEHAVIOR issue, not a conversion issue!
""")
else:
    print("Model is generating different coordinates across steps.")
