"""Analyze the debug logs to understand coordinate behavior."""

import json
import re
from pathlib import Path

print("=" * 80)
print("ANALYZING DEBUG LOGS - COORDINATE PATTERN")
print("=" * 80)

# Find all response files
response_files = sorted(Path('debug_logs').glob('step_*_response.json'))
coords_by_step = {}

print(f"\nFound {len(response_files)} response files\n")

for response_file in response_files:
    # Extract step number from filename
    match = re.search(r'step_(\d+)_response', response_file.name)
    if match:
        step = int(match.group(1))
        try:
            with open(response_file, 'r') as f:
                data = json.load(f)
                coords = data.get('original_coords', [])
                raw_response = data.get('raw_response', '')
                coords_by_step[step] = {
                    'coords': coords,
                    'response': raw_response
                }
        except Exception as e:
            print(f"Error reading step {step}: {e}")

print("COORDINATE HISTORY:")
print("-" * 80)
for step in sorted(coords_by_step.keys()):
    coords = coords_by_step[step]['coords']
    print(f"Step {step}: {coords}")

print("\n" + "=" * 80)
print("DETAILED COORDINATE ANALYSIS:")
print("=" * 80)

screen_width, screen_height = 160, 210

for step in sorted(coords_by_step.keys()):
    data = coords_by_step[step]
    coords = data['coords']

    if coords:
        coord_str = coords[0]  # e.g., "coord[884, 418]"
        # Extract numbers
        match = re.search(r'\[(\d+),\s*(\d+)\]', coord_str)
        if match:
            x, y = int(match.group(1)), int(match.group(2))

            # Convert to screen coordinates
            screen_x = round((x / 999.0) * screen_width)
            screen_y = round((y / 999.0) * screen_height)

            print(f"\nStep {step}:")
            print(f"  Model output: [{x:3d}, {y:3d}]")
            print(f"  Screen coords: ({screen_x:3d}, {screen_y:3d})")
            print(f"  Position: {x/999*100:5.1f}% across, {y/999*100:5.1f}% down")

            # Extract key parts of response
            response = data['response']
            if '## Thought:' in response:
                thought_start = response.index('## Thought:') + len('## Thought:')
                thought_end = response.index('## Action:') if '## Action:' in response else len(response)
                thought = response[thought_start:thought_end].strip()

                # Check for key phrases
                if 'adjust' in thought.lower():
                    print(f"  ⚠️  Mentions 'adjust' in thought")
                if 'same' in thought.lower() or 'repeat' in thought.lower():
                    print(f"  ⚠️  Aware of repetition")

print("\n" + "=" * 80)
print("REPETITION ANALYSIS:")
print("=" * 80)

# Group by coordinates
coord_groups = {}
for step in sorted(coords_by_step.keys()):
    coords = coords_by_step[step]['coords']
    if coords:
        coord_key = coords[0]
        if coord_key not in coord_groups:
            coord_groups[coord_key] = []
        coord_groups[coord_key].append(step)

print(f"\nUnique coordinate sets: {len(coord_groups)}")
print(f"Total steps: {len(coords_by_step)}")

for coord_key, steps in coord_groups.items():
    if len(steps) > 1:
        print(f"\n⚠️  REPEATED COORDINATES: {coord_key}")
        print(f"   Used in steps: {steps}")
        print(f"   Repeated {len(steps)} times")

print("\n" + "=" * 80)
print("CONCLUSION:")
print("=" * 80)

if len(coord_groups) == 1 and len(coords_by_step) > 1:
    print("""
🔴 STUCK IN LOOP!
  The model is outputting IDENTICAL coordinates across all steps.
  Even though it SAYS "adjusting coordinates," it outputs the same values.

  This is a MODEL GENERATION issue, NOT a coordinate conversion issue!
""")
elif len(coord_groups) < len(coords_by_step):
    print(f"""
⚠️  SOME REPETITION DETECTED
  {len(coord_groups)} unique coordinate sets across {len(coords_by_step)} steps.
  The model is sometimes repeating coordinates.
""")
else:
    print("""
✅ NO REPETITION
  Model is generating unique coordinates for each step.
""")
