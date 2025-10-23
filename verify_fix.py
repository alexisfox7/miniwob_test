"""Verify the coordinate conversion fix removes leftward bias."""

from agents.utils.coordinate_utils import CoordinateConverter
import random

def verify_fix():
    """Verify that the fix eliminates leftward/upward bias."""

    screen_width = 500
    screen_height = 210

    converter = CoordinateConverter(
        coordinate_type="relative",
        screen_width=screen_width,
        screen_height=screen_height
    )

    print("=" * 60)
    print("VERIFYING COORDINATE CONVERSION FIX")
    print("=" * 60)
    print(f"Screen dimensions: {screen_width}x{screen_height}")
    print()

    # Test key points
    test_cases = [
        (500, 500, "Center point"),
        (250, 500, "Left quarter"),
        (750, 500, "Right quarter"),
        (900, 100, "Near top-right"),
    ]

    print("KEY POINT TESTS:")
    print("-" * 60)
    for x_model, y_model, description in test_cases:
        x_screen, y_screen = converter.convert(x_model, y_model)
        expected_x = (x_model / 999.0) * screen_width
        expected_y = (y_model / 999.0) * screen_height
        x_diff = x_screen - expected_x
        y_diff = y_screen - expected_y

        print(f"{description:20} | Model: ({x_model:3d}, {y_model:3d}) "
              f"→ Screen: ({x_screen:3d}, {y_screen:3d}) | "
              f"Bias: ({x_diff:+.2f}, {y_diff:+.2f})")

    # Overall bias test
    print("\n" + "=" * 60)
    print("OVERALL BIAS TEST (1000 random points):")
    print("=" * 60)

    random.seed(42)
    total_x_bias = 0
    total_y_bias = 0
    total_x_abs_error = 0
    total_y_abs_error = 0
    num_samples = 1000

    for _ in range(num_samples):
        x_model = random.uniform(0, 999)
        y_model = random.uniform(0, 999)

        x_screen, y_screen = converter.convert(x_model, y_model)
        expected_x = (x_model / 999.0) * screen_width
        expected_y = (y_model / 999.0) * screen_height

        x_bias = x_screen - expected_x
        y_bias = y_screen - expected_y

        total_x_bias += x_bias
        total_y_bias += y_bias
        total_x_abs_error += abs(x_bias)
        total_y_abs_error += abs(y_bias)

    avg_x_bias = total_x_bias / num_samples
    avg_y_bias = total_y_bias / num_samples
    avg_x_abs_error = total_x_abs_error / num_samples
    avg_y_abs_error = total_y_abs_error / num_samples

    print(f"Average X bias: {avg_x_bias:+.3f} pixels")
    print(f"Average Y bias: {avg_y_bias:+.3f} pixels")
    print(f"Average X absolute error: {avg_x_abs_error:.3f} pixels")
    print(f"Average Y absolute error: {avg_y_abs_error:.3f} pixels")

    print("\n" + "=" * 60)
    print("RESULTS:")
    print("=" * 60)

    bias_threshold = 0.05  # Accept small numerical errors
    if abs(avg_x_bias) < bias_threshold and abs(avg_y_bias) < bias_threshold:
        print("✓ SUCCESS: No systematic bias detected!")
        print(f"  X bias: {avg_x_bias:+.3f} (within ±{bias_threshold} threshold)")
        print(f"  Y bias: {avg_y_bias:+.3f} (within ±{bias_threshold} threshold)")
    else:
        print("✗ FAILED: Systematic bias still present")
        print(f"  X bias: {avg_x_bias:+.3f} (threshold: ±{bias_threshold})")
        print(f"  Y bias: {avg_y_bias:+.3f} (threshold: ±{bias_threshold})")

    print("\nNote: Using round() produces minimal error (±0.5 pixels max)")
    print("      and eliminates systematic directional bias.")


if __name__ == "__main__":
    verify_fix()
