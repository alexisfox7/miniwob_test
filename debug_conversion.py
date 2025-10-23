"""Debug the exact coordinate conversion happening in the agent."""

# Simulate what happens in qwen3vl_agent.py
agent_output_coords = [69, 324]  # What the agent outputs (relative 0-999)
original_width = 332  # From agent logs
original_height = 214  # From agent logs
processed_width = 320  # From agent logs
processed_height = 192  # From agent logs
coordinate_type = "relative"  # From config

print("Agent output coordinates (relative 0-999):", agent_output_coords)
print(f"Original (what agent thinks): {original_width}x{original_height}")
print(f"Processed (what agent sees): {processed_width}x{processed_height}")
print(f"Coordinate type: {coordinate_type}")

# This is what qwen3vl_agent does (from line 383-385)
if coordinate_type == "relative":
    # scale from 0..999 grid
    x_scale = original_width / 999
    y_scale = original_height / 999
    converted_x = int(agent_output_coords[0] * x_scale)
    converted_y = int(agent_output_coords[1] * y_scale)

print(f"\nConverted by agent: ({converted_x}, {converted_y})")

# But the ACTUAL screenshot is 498x321!
actual_width = 498
actual_height = 321
print(f"\nActual browsergym screenshot: {actual_width}x{actual_height}")

# What we SHOULD convert to:
x_scale_correct = actual_width / 999
y_scale_correct = actual_height / 999
correct_x = int(agent_output_coords[0] * x_scale_correct)
correct_y = int(agent_output_coords[1] * y_scale_correct)

print(f"What we SHOULD click: ({correct_x}, {correct_y})")
