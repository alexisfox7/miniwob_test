"""Response parsing utilities for LLM outputs."""

import json
import logging
from typing import Tuple, List, Callable

logger = logging.getLogger(__name__)


class ResponseParser:
    """Parses LLM responses and converts them to executable actions."""

    def __init__(self, coordinate_converter: Callable[[float, float], Tuple[int, int]]):
        """
        Initialize response parser.

        Args:
            coordinate_converter: Function that converts model coords to screen coords
        """
        self.coordinate_converter = coordinate_converter
        self.min_steps_before_terminate = 2  # Minimum steps before allowing termination

    def extract_section(self, response: str, section_header: str) -> str:
        """
        Extract a section from the structured response.

        Args:
            response: Full model response
            section_header: Section to extract (e.g., "## Observation:", "## Thought:")

        Returns:
            Extracted section text, or empty string if not found
        """
        lines = response.split("\n")
        section_lines = []
        in_section = False

        for line in lines:
            # Check if we're starting a new section
            if line.strip().startswith("##"):
                if line.strip().startswith(section_header):
                    in_section = True
                    continue
                elif in_section:
                    # Hit a different section, stop
                    break

            if in_section:
                section_lines.append(line)

        return "\n".join(section_lines).strip()

    def validate_termination(self, response: str, step_num: int) -> bool:
        """
        Validate if termination is appropriate based on thought quality.

        Args:
            response: Full model response
            step_num: Current step number

        Returns:
            True if termination is allowed, False if blocked
        """
        # Block termination before minimum steps
        if step_num < self.min_steps_before_terminate:
            logger.warning(f"Blocking termination at step {step_num} (min {self.min_steps_before_terminate})")
            return False

        # Extract thought section
        thought = self.extract_section(response, "## Thought:")
        observation = self.extract_section(response, "## Observation:")

        if not thought or not observation:
            logger.warning("Missing Thought or Observation section, blocking termination")
            return False

        # Check for verification keywords in thought or observation
        verification_keywords = [
            "verified", "confirmed", "can see", "shows that",
            "task is complete", "successfully completed", "finished",
            "all requirements", "everything is done", "objective achieved"
        ]

        combined_text = (thought + " " + observation).lower()
        has_verification = any(keyword in combined_text for keyword in verification_keywords)

        if not has_verification:
            logger.warning("No verification evidence in Thought/Observation, blocking termination")
            return False

        return True

    def parse(self, response: str) -> Tuple[str, List[str], List[str]]:
        """
        Parse LLM response and extract actions.

        Args:
            response: Model output text

        Returns:
            Tuple of (low_level_instruction, pyautogui_code_list, original_coords_list)
        """
        low_level_instruction = ""
        pyautogui_code: List[str] = []
        original_coords: List[str] = []  # Track original model coordinates

        if response is None or not response.strip():
            return low_level_instruction, pyautogui_code, original_coords

        def process_tool_call(json_str: str) -> None:
            """Process a single tool call JSON."""
            try:
                tool_call = json.loads(json_str)
                if tool_call.get("name") == "computer_use":
                    args = tool_call["arguments"]
                    action = args["action"]

                    if action == "left_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            pyautogui_code.append(f"pyautogui.click({adj_x}, {adj_y})")
                            original_coords.append(f"coord[{x}, {y}]")
                        else:
                            pyautogui_code.append("pyautogui.click()")

                    elif action == "right_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            pyautogui_code.append(
                                f"pyautogui.rightClick({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.rightClick()")

                    elif action == "middle_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            pyautogui_code.append(
                                f"pyautogui.middleClick({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.middleClick()")

                    elif action == "double_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            pyautogui_code.append(
                                f"pyautogui.doubleClick({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.doubleClick()")

                    elif action == "type":
                        text = args.get("text", "")
                        pyautogui_code.append(f"pyautogui.typewrite('{text}')")

                    elif action == "key":
                        keys = args.get("keys", [])
                        if isinstance(keys, list):
                            cleaned_keys = []
                            for key in keys:
                                if isinstance(key, str):
                                    # Clean up key formatting
                                    if key.startswith("keys=["):
                                        key = key[6:]
                                    if key.endswith("]"):
                                        key = key[:-1]
                                    if key.startswith("['") or key.startswith('["'):
                                        key = key[2:] if len(key) > 2 else key
                                    if key.endswith("']") or key.endswith('"]'):
                                        key = key[:-2] if len(key) > 2 else key
                                    key = key.strip()
                                    cleaned_keys.append(key)
                                else:
                                    cleaned_keys.append(key)
                            keys = cleaned_keys

                        keys_str = ", ".join([f"'{key}'" for key in keys])
                        if len(keys) > 1:
                            pyautogui_code.append(f"pyautogui.hotkey({keys_str})")
                        else:
                            pyautogui_code.append(f"pyautogui.press({keys_str})")

                    elif action == "scroll":
                        pixels = args.get("pixels", 0)
                        pyautogui_code.append(f"pyautogui.scroll({pixels})")

                    elif action == "wait":
                        pyautogui_code.append("WAIT")

                    elif action == "terminate":
                        pyautogui_code.append("DONE")

                    elif action == "mouse_move":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            pyautogui_code.append(
                                f"pyautogui.moveTo({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.moveTo(0, 0)")

                    elif action == "left_click_drag":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = self.coordinate_converter(x, y)
                            duration = args.get("duration", 0.5)
                            pyautogui_code.append(
                                f"pyautogui.dragTo({adj_x}, {adj_y}, duration={duration})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.dragTo(0, 0)")
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"Failed to parse tool call: {e}")

        # Parse response line by line
        lines = response.split("\n")
        inside_tool_call = False
        current_tool_call: List[str] = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Extract action description
            if line.lower().startswith("action:"):
                if not low_level_instruction:
                    low_level_instruction = line.split("Action:")[-1].strip()
                continue

            # Handle tool call blocks
            if line.startswith("<tool_call>"):
                inside_tool_call = True
                continue
            elif line.startswith("</tool_call>"):
                if current_tool_call:
                    process_tool_call("\n".join(current_tool_call))
                    current_tool_call = []
                inside_tool_call = False
                continue

            if inside_tool_call:
                current_tool_call.append(line)
                continue

            # Try to parse standalone JSON
            if line.startswith("{") and line.endswith("}"):
                try:
                    json_obj = json.loads(line)
                    if "name" in json_obj and "arguments" in json_obj:
                        process_tool_call(line)
                except json.JSONDecodeError:
                    pass

        # Process any remaining tool call
        if current_tool_call:
            process_tool_call("\n".join(current_tool_call))

        # Generate default instruction if none provided
        if not low_level_instruction and len(pyautogui_code) > 0:
            action_type = pyautogui_code[0].split(".", 1)[1].split("(", 1)[0]
            low_level_instruction = f"Performing {action_type} action"

        return low_level_instruction, pyautogui_code, original_coords
