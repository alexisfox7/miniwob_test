"""Test coordinate conversion for potential leftward bias."""

from agents.utils.coordinate_utils import CoordinateConverter


def test_coordinate_conversion():
    """Test coordinate conversion with various inputs to detect bias."""

    # Example screen dimensions (MiniWoB-like)
    screen_width = 500
    screen_height = 210

    converter = CoordinateConverter(
        coordinate_type="relative",
        screen_width=screen_width,
        screen_height=screen_height
    )

    print("=" * 60)
    print("COORDINATE CONVERSION BIAS TEST")
    print("=" * 60)
    print(f"Screen dimensions: {screen_width}x{screen_height}")
    print(f"Coordinate type: relative (0-999 range)")
    print()

    # Test points across the screen
    test_cases = [
        # Format: (x_model, y_model, expected_description)
        (0, 0, "Top-left corner"),
        (999, 0, "Top-right corner"),
        (0, 999, "Bottom-left corner"),
        (999, 999, "Bottom-right corner"),
        (499.5, 499.5, "Center (499.5/999)"),
        (500, 500, "Center (500/999)"),
        (250, 500, "Left quarter (250/999)"),
        (500, 500, "Center (500/999)"),
        (750, 500, "Right quarter (750/999)"),
        (100, 100, "Near top-left"),
        (900, 100, "Near top-right"),
    ]

    print("TEST RESULTS:")
    print("-" * 60)

    for x_model, y_model, description in test_cases:
        x_screen, y_screen = converter.convert(x_model, y_model)

        # Calculate what the conversion should theoretically be
        expected_x = (x_model / 999.0) * screen_width
        expected_y = (y_model / 999.0) * screen_height

        # Check if there's any bias from truncation
        x_diff = x_screen - expected_x
        y_diff = y_screen - expected_y

        print(f"{description:25} | Model: ({x_model:6.1f}, {y_model:6.1f}) "
              f"→ Screen: ({x_screen:3d}, {y_screen:3d}) | "
              f"Expected: ({expected_x:6.2f}, {expected_y:6.2f}) | "
              f"Diff: ({x_diff:+.2f}, {y_diff:+.2f})")

    print()
    print("=" * 60)
    print("ANALYSIS:")
    print("=" * 60)

    # Check the conversion formula
    print("\nConversion formula used:")
    print("  x_screen = int((x_model / 999.0) * screen_width)")
    print("  y_screen = int((y_model / 999.0) * screen_height)")

    print("\nPotential issues:")
    print("1. Using int() truncates decimal values (always rounds DOWN)")
    print("   - This creates a slight leftward/upward bias")
    print("   - Example: int(249.9) = 249 (not 250)")

    print("\n2. The 0-999 range has 1000 points but is normalized by 999")
    print("   - Point 999 maps to screen edge correctly")
    print("   - But point 500 doesn't map to exact center!")
    print(f"   - Point 500 maps to: {int((500/999.0) * screen_width)} "
          f"(expected center: {screen_width/2})")

    print("\n3. Better approach would be:")
    print("   - Use round() instead of int() for better rounding")
    print("   - OR use int(x + 0.5) for rounding to nearest")

    # Demonstrate the bias with center point
    print("\n" + "=" * 60)
    print("CENTER POINT BIAS DEMONSTRATION:")
    print("=" * 60)
    center_model = 499.5  # Mathematical center of 0-999
    x_current, _ = converter.convert(center_model, center_model)
    x_with_round = round((center_model / 999.0) * screen_width)

    print(f"Screen width: {screen_width}, true center: {screen_width/2}")
    print(f"Model center point: {center_model}")
    print(f"Current (int): {x_current}")
    print(f"With round(): {x_with_round}")
    print(f"Bias: {x_current - screen_width/2:.1f} pixels")

    # Test with many points to see overall bias
    print("\n" + "=" * 60)
    print("OVERALL BIAS ANALYSIS (100 random points):")
    print("=" * 60)

    import random
    random.seed(42)

    total_x_bias = 0
    total_y_bias = 0
    num_samples = 100

    for _ in range(num_samples):
        x_model = random.uniform(0, 999)
        y_model = random.uniform(0, 999)

        x_screen, y_screen = converter.convert(x_model, y_model)
        expected_x = (x_model / 999.0) * screen_width
        expected_y = (y_model / 999.0) * screen_height

        total_x_bias += (x_screen - expected_x)
        total_y_bias += (y_screen - expected_y)

    avg_x_bias = total_x_bias / num_samples
    avg_y_bias = total_y_bias / num_samples

    print(f"Average X bias: {avg_x_bias:.3f} pixels (negative = leftward)")
    print(f"Average Y bias: {avg_y_bias:.3f} pixels (negative = upward)")
    print("\nConclusion: Using int() creates consistent leftward/upward bias!")


if __name__ == "__main__":
    test_coordinate_conversion()
