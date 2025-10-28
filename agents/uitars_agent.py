import ast
import base64
import json
import logging
import math
import re
import time
import os
from io import BytesIO
from typing import Dict, List, Tuple
from datetime import datetime

import backoff
import openai
from openai import OpenAI
from PIL import Image
from requests.exceptions import SSLError
from google.api_core.exceptions import (
    InvalidArgument,
    ResourceExhausted,
    InternalServerError,
    BadRequest,
)


logger = None
MAX_RETRY_TIMES = 5


def parse_action(action_str):
    """Parse action string to extract function and arguments"""
    try:
        node = ast.parse(action_str, mode='eval')
        if not isinstance(node, ast.Expression):
            raise ValueError("Not an expression")

        call = node.body
        if not isinstance(call, ast.Call):
            raise ValueError("Not a function call")

        # Get function name
        if isinstance(call.func, ast.Name):
            func_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            func_name = call.func.attr
        else:
            func_name = None

        # Get keyword arguments
        kwargs = {}
        for kw in call.keywords:
            key = kw.arg
            if isinstance(kw.value, ast.Constant):
                value = kw.value.value
            elif isinstance(kw.value, ast.Str):
                value = kw.value.s
            else:
                value = None
            kwargs[key] = value

        return {
            'function': func_name,
            'args': kwargs
        }
    except Exception as e:
        logger.error(f"Failed to parse action '{action_str}': {e}")
        return None


def parse_uitars_response(text, screen_width, screen_height):
    """Parse UI-TARS response to extract thought and action"""
    text = text.strip()

    # Stop at "assistant" token if present (model sometimes continues generating)
    if "assistant" in text:
        text = text.split("assistant")[0].strip()

    # Extract thought if present
    thought = None
    if "Thought:" in text:
        thought_match = re.search(r"Thought:\s*(.+?)(?=\s*Action:|$)", text, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()

    # Extract action (take FIRST action, not last)
    if "Action:" not in text:
        return None

    action_parts = text.split("Action:")
    if len(action_parts) < 2:
        return None

    # Take the first action after "Action:"
    action_str = action_parts[1].strip()

    # Take only the first line/action (stop at newline)
    action_str = action_str.split("\n")[0].strip()

    # Parse the action
    parsed = parse_action(action_str)
    if not parsed:
        return None

    action_type = parsed["function"]
    params = parsed["args"]

    result = {
        "thought": thought,
        "action_type": action_type,
        "params": params,
        "text": text
    }

    return result


def uitars_to_pyautogui(action_dict, screen_width, screen_height, coordinate_type="absolute"):
    """Convert UI-TARS action format to pyautogui code"""
    action_type = action_dict.get("action_type")
    params = action_dict.get("params", {})

    pyautogui_code = []

    if action_type == "click":
        # Parse start_box coordinates (absolute pixels)
        start_box = params.get("start_box", "")
        if start_box:
            # Remove parentheses and parse
            coords = start_box.replace("(", "").replace(")", "").split(",")
            if len(coords) >= 2:
                # Use coordinates directly as pixels
                x = int(float(coords[0]))
                y = int(float(coords[1]))
                pyautogui_code.append(f"pyautogui.click({x}, {y})")

    elif action_type == "type":
        content = params.get("content", "")
        if content:
            pyautogui_code.append(f"pyautogui.typewrite('{content}')")

    elif action_type == "hotkey":
        keys = params.get("hotkey", "")
        if keys:
            keys_list = keys.split()
            keys_str = ", ".join([f"'{k}'" for k in keys_list])
            if len(keys_list) > 1:
                pyautogui_code.append(f"pyautogui.hotkey({keys_str})")
            else:
                pyautogui_code.append(f"pyautogui.press({keys_str})")

    elif action_type == "finished":
        pyautogui_code.append("DONE")

    elif action_type == "wait":
        pyautogui_code.append("WAIT")

    return pyautogui_code


class UITARSAgent:
    def __init__(
        self,
        platform: str = "ubuntu",
        model: str = "bytedance/ui-tars-1.5-7b",
        max_tokens: int = 2000,
        top_p: float = 0.9,
        temperature: float = 0.0,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 4,
        coordinate_type: str = "relative",
    ):
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.history_n = history_n
        self.coordinate_type = coordinate_type

        self.thoughts = []
        self.actions = []
        self.action_coordinates = []
        self.observations = []
        self.responses = []
        self.screenshots = []

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        """
        Predict the next action(s) based on the current observation.
        Returns (response, pyautogui_code).
        """
        screenshot_bytes = obs["screenshot"]

        # Get screen dimensions
        image = Image.open(BytesIO(screenshot_bytes))
        width, height = image.size
        logger.info(f"Original screen resolution: {width}x{height}")

        # Store screenshot
        base64_image = base64.b64encode(screenshot_bytes).decode("utf-8")
        self.screenshots.append(base64_image)

        # Build prompt
        current_step = len(self.actions)

        # Get previous actions
        history_start_idx = max(0, current_step - self.history_n)
        previous_actions = []
        for i in range(history_start_idx, current_step):
            if i < len(self.actions):
                action_desc = self.actions[i]
                if i < len(self.action_coordinates) and self.action_coordinates[i]:
                    coords = self.action_coordinates[i]
                    action_desc = f"{action_desc} at coordinates {coords}"
                previous_actions.append(f"Step {i+1}: {action_desc}")
        previous_actions_str = "\n".join(previous_actions) if previous_actions else "None"

        # System prompt for UI-TARS
        system_prompt = f"""You are a UI automation agent. Your task is to interact with web interfaces by clicking, typing, and using keyboard shortcuts.

# Screen Information
* The screen resolution is exactly {width}x{height} pixels
* Use ABSOLUTE PIXEL coordinates where (0,0) is top-left and ({width},{height}) is bottom-right
* For example, if the screen is 160x210:
  - Top-left corner: (0, 0)
  - Center: (80, 105)
  - Bottom-right: (160, 210)

# Available Actions
You can use these actions:
- click(start_box=(x, y)): Click at the specified pixel coordinates
- type(content='text'): Type the specified text
- hotkey(hotkey='key1 key2'): Press keyboard shortcut (e.g., 'ctrl c')
- finished(): Task is complete

# Response Format
For each step, respond in this format:

Thought: [Your reasoning about what to do and why, including where you see the element in the screenshot]
Action: action_name(param1=value1, param2=value2)

# Example
Thought: I can see the Submit button in the screenshot located near the center-right area, approximately at pixel position (100, 120)
Action: click(start_box=(100, 120))

# Rules
- Always include both Thought and Action
- Use exact function syntax with parentheses and keyword arguments
- Coordinates must be in PIXEL values from 0 to {width} (width) and 0 to {height} (height)
- Carefully observe the screenshot to estimate pixel positions
- Only use actions listed above
"""

        user_prompt = f"""Task: {instruction}

Previous actions:
{previous_actions_str}

Based on the screenshot, what action should you take next?"""

        # Build messages with history
        messages = [
            {"role": "system", "content": system_prompt}
        ]

        # Add history (last history_n interactions)
        if len(self.responses) > 0:
            history_len = min(self.history_n, len(self.responses))
            history_screenshots = self.screenshots[-history_len-1:-1]
            history_responses = self.responses[-history_len:]

            for idx in range(history_len):
                # Add screenshot
                if idx < len(history_screenshots):
                    img_url = f"data:image/png;base64,{history_screenshots[idx]}"
                    messages.append({
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_url}},
                            {"type": "text", "text": user_prompt if idx == 0 else "What's the next action?"}
                        ]
                    })

                # Add assistant response
                messages.append({
                    "role": "assistant",
                    "content": history_responses[idx]
                })

        # Add current screenshot
        curr_img_url = f"data:image/png;base64,{base64_image}"
        if len(self.responses) == 0:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": curr_img_url}},
                    {"type": "text", "text": user_prompt}
                ]
            })
        else:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": curr_img_url}}
                ]
            })

        # Call LLM
        response = self.call_llm(messages)
        logger.info(f"UI-TARS Output: {response}")

        self.responses.append(response)

        # Parse response
        parsed = parse_uitars_response(response, width, height)

        if not parsed:
            logger.error("Failed to parse response")
            return response, ["WAIT"]

        # Convert to pyautogui
        pyautogui_code = uitars_to_pyautogui(parsed, width, height)

        # Extract coordinates if available (absolute pixels)
        extracted_coords = None
        if parsed["params"].get("start_box"):
            coords_str = parsed["params"]["start_box"]
            coords = coords_str.replace("(", "").replace(")", "").split(",")
            if len(coords) >= 2:
                x = int(float(coords[0]))
                y = int(float(coords[1]))
                extracted_coords = [x, y]

        # Record action
        action_desc = parsed.get("thought", "Action performed")
        self.actions.append(action_desc)
        self.action_coordinates.append(extracted_coords)

        logger.info(f"Pyautogui code: {pyautogui_code}")

        return response, pyautogui_code

    @backoff.on_exception(
        backoff.constant,
        (
            SSLError,
            openai.RateLimitError,
            openai.BadRequestError,
            openai.InternalServerError,
            InvalidArgument,
            ResourceExhausted,
            InternalServerError,
            BadRequest,
        ),
        interval=30,
        max_tries=5,
    )
    def call_llm(self, messages):
        """Call LLM API"""
        base_url = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "")
        client = OpenAI(base_url=base_url, api_key=api_key)

        for attempt in range(1, MAX_RETRY_TIMES + 1):
            logger.info(f"[UI-TARS] Generating content with model: {self.model} (attempt {attempt}/{MAX_RETRY_TIMES})")
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.error(f"[UI-TARS] Error calling model: {e}")
                if attempt < MAX_RETRY_TIMES:
                    time.sleep(5)
                    continue
                break
        return ""

    def reset(self, _logger=None):
        global logger
        logger = (
            _logger if _logger is not None
            else logging.getLogger("desktopenv.uitars_agent")
        )

        self.thoughts = []
        self.actions = []
        self.action_coordinates = []
        self.observations = []
        self.responses = []
        self.screenshots = []
