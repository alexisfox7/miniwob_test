"""Compare our implementation with Qwen-VL's official implementation."""

print("=" * 80)
print("CODE COMPARISON: Our Implementation vs Qwen-VL Official")
print("=" * 80)

print("\n" + "=" * 80)
print("1. CONVERSION FROM MODEL COORDS (0-999) TO SCREEN PIXELS")
print("=" * 80)

print("\n--- QWEN-VL OFFICIAL CODE ---")
print("""
def _convert_point_format_to_abs_origin(point, image_ele: dict, *, src_format: str):
    x, y = point
    ...
    elif src_format == "qwen-vl":
        new_point = [
            int(x / 999 * image_ele["width"]),
            int(y / 999 * image_ele["height"]),
        ]
    ...
    return new_point
""")

print("\n--- OUR CODE (BEFORE FIX) ---")
print("""
def convert(self, x: float, y: float) -> Tuple[int, int]:
    if self.coordinate_type == "relative":
        x_screen = int((x / 999.0) * self.screen_width)
        y_screen = int((y / 999.0) * self.screen_height)
        return x_screen, y_screen
""")

print("\n--- OUR CODE (AFTER FIX) ---")
print("""
def convert(self, x: float, y: float) -> Tuple[int, int]:
    if self.coordinate_type == "relative":
        x_screen = round((x / 999.0) * self.screen_width)
        y_screen = round((y / 999.0) * self.screen_height)
        return x_screen, y_screen
""")

print("\n" + "=" * 80)
print("KEY DIFFERENCES:")
print("=" * 80)
print("✓ SAME: Both divide by 999 (not 1000)")
print("✓ SAME: Both multiply by screen dimensions")
print("✗ DIFFERENT: They use int(), we NOW use round()")
print("\nIMPLICATION: Our fix eliminates the bias their code has!")

print("\n" + "=" * 80)
print("2. CONVERSION FROM SCREEN PIXELS TO MODEL COORDS (0-999)")
print("=" * 80)

print("\n--- QWEN-VL OFFICIAL CODE ---")
print("""
def _convert_point_format_from_abs_origin(point, image_ele: dict, *, tgt_format: str):
    x, y = point
    ...
    elif tgt_format == "qwen-vl":
        new_point = [
            int(x / image_ele["width"] * 999),
            int(y / image_ele["height"] * 999),
        ]
    ...
    return new_point
""")

print("\n--- OUR CODE ---")
print("We don't have this direction of conversion (we only convert FROM model TO screen)")
print("This makes sense because:")
print("  - Model outputs coords in 0-999 range")
print("  - We convert TO screen pixels for execution")
print("  - We don't need to convert back")

print("\n" + "=" * 80)
print("3. ARCHITECTURE COMPARISON")
print("=" * 80)

print("\n--- QWEN-VL OFFICIAL ---")
print("- Bidirectional conversion (to and from multiple formats)")
print("- Supports: abs_origin, abs_resized, qwen-vl, rel, molmo")
print("- Two-step conversion: any_format → abs_origin → any_format")
print("- Uses int() throughout")
print("- Also handles bounding boxes (not just points)")

print("\n--- OUR IMPLEMENTATION ---")
print("- Unidirectional: model coords → screen pixels only")
print("- Supports two modes: 'relative' (0-999) and 'absolute' (pixels)")
print("- Single-step direct conversion")
print("- NOW uses round() for better accuracy")
print("- Points only (no bbox support)")

print("\n" + "=" * 80)
print("4. POTENTIAL ISSUES IN THEIR CODE")
print("=" * 80)

# Test their round-trip conversion
def their_to_qwen_vl(x, y, width, height):
    return int(x / width * 999), int(y / height * 999)

def their_from_qwen_vl(x, y, width, height):
    return int(x / 999 * width), int(y / 999 * height)

# Test point
orig_x, orig_y = 250, 105  # MiniWoB center
width, height = 500, 210

# Round trip
qwen_x, qwen_y = their_to_qwen_vl(orig_x, orig_y, width, height)
back_x, back_y = their_from_qwen_vl(qwen_x, qwen_y, width, height)

print(f"\nRound-trip test with their code:")
print(f"  Original: ({orig_x}, {orig_y})")
print(f"  → Qwen-VL: ({qwen_x}, {qwen_y})")
print(f"  → Back to abs: ({back_x}, {back_y})")
print(f"  LOSS: ({orig_x - back_x}, {orig_y - back_y}) pixels!")

# With round
def fixed_to_qwen_vl(x, y, width, height):
    return round(x / width * 999), round(y / height * 999)

def fixed_from_qwen_vl(x, y, width, height):
    return round(x / 999 * width), round(y / 999 * height)

qwen_x_fixed, qwen_y_fixed = fixed_to_qwen_vl(orig_x, orig_y, width, height)
back_x_fixed, back_y_fixed = fixed_from_qwen_vl(qwen_x_fixed, qwen_y_fixed, width, height)

print(f"\nRound-trip test with round():")
print(f"  Original: ({orig_x}, {orig_y})")
print(f"  → Qwen-VL: ({qwen_x_fixed}, {qwen_y_fixed})")
print(f"  → Back to abs: ({back_x_fixed}, {back_y_fixed})")
print(f"  DIFFERENCE: ({abs(orig_x - back_x_fixed)}, {abs(orig_y - back_y_fixed)}) pixels")

print("\n" + "=" * 80)
print("5. SHOULD WE ADOPT THEIR APPROACH?")
print("=" * 80)

print("\nNO - Here's why:")
print("✗ Their int() creates systematic bias")
print("✗ Their bidirectional conversion loses precision in round-trips")
print("✗ They may not have noticed because they test different tasks")
print("\n✓ Our round() fix is more accurate")
print("✓ Our unidirectional conversion is simpler and sufficient")
print("✓ Better for precise clicking tasks like MiniWoB")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
print("Our implementation is SIMPLER and MORE ACCURATE than theirs.")
print("We use the same core formula (x/999*width) but with better rounding.")
print("The round() fix we applied is an IMPROVEMENT over their approach!")
