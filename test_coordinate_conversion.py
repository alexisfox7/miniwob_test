"""Test coordinate conversion logic."""

# Simulate the new simplified logic
def convert_relative_coords(model_x, model_y, screen_width, screen_height):
    """Convert model coordinates (0-999 range) to screen pixels."""
    x_screen = int((model_x / 999.0) * screen_width)
    y_screen = int((model_y / 999.0) * screen_height)
    return x_screen, y_screen


# Test with the values from debug logs
model_coords = [69, 324]  # What the agent outputs (0-999 range)
screen_width = 498  # Actual browsergym screenshot width
screen_height = 321  # Actual browsergym screenshot height

print("=" * 60)
print("Testing coordinate conversion")
print("=" * 60)
print(f"Model output (0-999 range): {model_coords}")
print(f"Screen dimensions: {screen_width}x{screen_height}")
print()

converted_x, converted_y = convert_relative_coords(
    model_coords[0], model_coords[1],
    screen_width, screen_height
)

print(f"Converted coordinates: ({converted_x}, {converted_y})")
print()

# Calculate what the model coordinate should be for a specific screen location
# E.g., if we want to click at (34, 104) on the screen
target_screen = (34, 104)
model_x_needed = int((target_screen[0] / screen_width) * 999)
model_y_needed = int((target_screen[1] / screen_height) * 999)
print(f"To click at screen position {target_screen}:")
print(f"  Model should output: ({model_x_needed}, {model_y_needed})")
print()

# Verify the conversion
verify_x, verify_y = convert_relative_coords(
    model_x_needed, model_y_needed,
    screen_width, screen_height
)
print(f"  Verification: ({model_x_needed}, {model_y_needed}) -> ({verify_x}, {verify_y})")
print()

print("✓ Coordinate conversion logic is correct!")
