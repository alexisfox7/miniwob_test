"""Analyze the coordinate conversion from Qwen-VL repo."""

# Their code for converting FROM qwen-vl format (0-999) to absolute pixels
def their_conversion_to_abs(x, y, width, height):
    """Their implementation using int()"""
    new_x = int(x / 999 * width)
    new_y = int(y / 999 * height)
    return new_x, new_y

def fixed_conversion_to_abs(x, y, width, height):
    """Fixed version using round()"""
    new_x = round(x / 999 * width)
    new_y = round(y / 999 * height)
    return new_x, new_y

# Test with their example
width = 1920
height = 1080

print("=" * 70)
print("ANALYZING QWEN-VL COORDINATE CONVERSION CODE")
print("=" * 70)
print(f"\nScreen dimensions: {width}x{height}")
print("\nTheir code converts FROM 0-999 range TO absolute pixels using:")
print("  int(x / 999 * width)")
print("  int(y / 999 * height)")
print("\nThis has the SAME leftward/upward bias issue!\n")

# Test conversions
test_points = [
    (500, 500, "Center"),
    (750, 500, "Right quarter"),
    (999, 999, "Bottom-right corner"),
    (100, 100, "Near top-left"),
]

print("-" * 70)
print("COMPARISON:")
print("-" * 70)
print(f"{'Description':<20} | {'Qwen (0-999)':<12} | {'Their int()':<12} | {'Fixed round()':<12} | {'Bias'}")
print("-" * 70)

for x, y, desc in test_points:
    their_x, their_y = their_conversion_to_abs(x, y, width, height)
    fixed_x, fixed_y = fixed_conversion_to_abs(x, y, width, height)

    # Calculate expected (exact) value
    exact_x = x / 999 * width
    exact_y = y / 999 * height

    their_bias_x = their_x - exact_x
    their_bias_y = their_y - exact_y

    print(f"{desc:<20} | ({x:3d}, {y:3d})  | ({their_x:4d}, {their_y:4d}) | "
          f"({fixed_x:4d}, {fixed_y:4d}) | ({their_bias_x:+.2f}, {their_bias_y:+.2f})")

print("\n" + "=" * 70)
print("KEY INSIGHT:")
print("=" * 70)
print("The Qwen-VL repository uses int() which has the same bias issue.")
print("However, they might:")
print("  1. Not have noticed the bias yet")
print("  2. Accept it as acceptable for their use case")
print("  3. Have a different coordinate system that compensates")
print("\nFor precise clicking in MiniWoB tasks, round() is more accurate!")

# Additional note about their conversion TO qwen-vl format
print("\n" + "=" * 70)
print("THEIR CONVERSION TO QWEN-VL FORMAT:")
print("=" * 70)
print("When converting FROM absolute pixels TO 0-999 range, they use:")
print("  int(x / width * 999)")
print("  int(y / height * 999)")
print("\nThis creates a DOUBLE bias:")
print("  1. First bias: converting TO 0-999 (truncates)")
print("  2. Second bias: converting FROM 0-999 (truncates again)")
print("\nThis compounds the leftward/upward bias in round-trip conversions!")

# Demonstrate round-trip error
print("\n" + "=" * 70)
print("ROUND-TRIP ERROR DEMONSTRATION:")
print("=" * 70)

# Start with an absolute pixel coordinate
orig_x, orig_y = 960, 540  # Center of 1920x1080
print(f"Original absolute position: ({orig_x}, {orig_y})")

# Convert to qwen-vl format (0-999) - THEIR WAY
qwen_x = int(orig_x / width * 999)
qwen_y = int(orig_y / height * 999)
print(f"After converting to qwen-vl (int): ({qwen_x}, {qwen_y})")

# Convert back to absolute - THEIR WAY
back_x = int(qwen_x / 999 * width)
back_y = int(qwen_y / 999 * height)
print(f"After converting back to abs (int): ({back_x}, {back_y})")
print(f"Round-trip error: ({back_x - orig_x}, {back_y - orig_y}) pixels")

print("\n--- WITH ROUND() FIX ---")
# With round()
qwen_x_fixed = round(orig_x / width * 999)
qwen_y_fixed = round(orig_y / height * 999)
print(f"After converting to qwen-vl (round): ({qwen_x_fixed}, {qwen_y_fixed})")

back_x_fixed = round(qwen_x_fixed / 999 * width)
back_y_fixed = round(qwen_y_fixed / 999 * height)
print(f"After converting back to abs (round): ({back_x_fixed}, {back_y_fixed})")
print(f"Round-trip error: ({back_x_fixed - orig_x}, {back_y_fixed - orig_y}) pixels")
