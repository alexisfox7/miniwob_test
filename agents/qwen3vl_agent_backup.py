import base64
import json
import logging
import time
import os
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Tuple

# Removed DashScope - now using OpenRouter API only
import backoff
import openai
from PIL import Image
from requests.exceptions import SSLError

from .utils import process_image, CoordinateConverter, ResponseParser


logger = None

MAX_RETRY_TIMES = 5


class Qwen3VLAgent:

    def __init__(
        self,
        platform: str = "ubuntu",
        model: str = "qwen3-vl-8b-instruct",  # OpenRouter model format # qwen3-vl-8b-thinking or qwen3-vl-8b-instruct
        max_tokens: int = 4096,
        top_p: float = 0.9,
        temperature: float = 0.0,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 4,
        add_thought_prefix: bool = False,
        coordinate_type: str = "relative",  # "relative" (0-999) or "absolute" (pixels)
    ):
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.history_n = history_n
        self.add_thought_prefix = add_thought_prefix
        self.coordinate_type = coordinate_type

        assert action_space in ["pyautogui"], "Invalid action space"
        assert observation_type in ["screenshot"], "Invalid observation type"

        self.thoughts = []
        self.actions = []
        self.observations = []
        self.responses = []
        self.screenshots = []

        # Initialize utilities
        self.coord_converter = CoordinateConverter(coordinate_type=coordinate_type)
        self.response_parser = ResponseParser(
            coordinate_converter=self.coord_converter.convert
        )

    def predict(self, instruction: str, obs: Dict) -> List:
        """
        Predict the next action(s) based on the current observation.
        Returns (response, pyautogui_code).
        """
        screenshot_bytes = obs["screenshot"]

        # Get actual screen dimensions for coordinate conversion
        # These should come from the environment
        screen_width = obs.get("screen_width")
        screen_height = obs.get("screen_height")

        # If not provided, extract from screenshot image
        if screen_width is None or screen_height is None:
            image = Image.open(BytesIO(screenshot_bytes))
            screen_width, screen_height = image.size

        logger.debug(f"Screen resolution: {screen_width}x{screen_height}")

        # Process/resize image for the model
        processed_image = process_image(screenshot_bytes)
        processed_img = Image.open(BytesIO(base64.b64decode(processed_image)))
        processed_width, processed_height = processed_img.size
        logger.debug(f"Processed image resolution: {processed_width}x{processed_height}")

        # Update coordinate converter with current dimensions
        self.coord_converter.update_dimensions(
            screen_width=screen_width,
            screen_height=screen_height,
            processed_width=processed_width,
            processed_height=processed_height,
        )

        self.screenshots.append(processed_image)

        current_step = len(self.actions)
        history_start_idx = max(0, current_step - self.history_n)

        previous_actions = []
        for i in range(history_start_idx): 
            if i < len(self.actions):
                previous_actions.append(f"Step {i+1}: {self.actions[i]}")
        previous_actions_str = (
            "\n".join(previous_actions) if previous_actions else "None"
        )

        description_prompt_lines = [
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.",
            (
                f"* The screen's resolution is {processed_width}x{processed_height}."
                if self.coordinate_type == "absolute"
                else "* The screen's resolution is 1000x1000."
            ),
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
            "* IMPORTANT: After clicking, look at the new screenshot to verify if the task is actually complete. If the page hasn't changed or the task isn't done, try clicking again with adjusted coordinates.",
            "* IMPORTANT: Only use terminate action when you can SEE in the screenshot that the task is successfully completed. Do not assume success without visual confirmation.",
            "* If your click doesn't seem to work (page looks the same), try clicking the same element again with slightly adjusted coordinates, or try a different approach.",
        ]
        description_prompt = "\n".join(description_prompt_lines)

        action_description_prompt = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action).
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: End the task and indicate completion status (success or failure).
        """

        tools_def = {
            "type": "function", 
            "function": {
                "name_for_human": "computer_use", 
                "name": "computer_use", 
                "description": description_prompt,
                "parameters": {
                    "properties": {
                        "action": {
                            "description": action_description_prompt,
                            "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag",
                                     "right_click", "middle_click", "double_click", "scroll", "wait", "terminate"],
                            "type": "string"
                        },
                        "keys": {"description": "Required only by `action=key`.", "type": "array"}, 
                        "text": {"description": "Required only by `action=type`.", "type": "string"}, 
                        "coordinate": {"description": "The x,y coordinates for mouse actions.", "type": "array"}, 
                        "pixels": {"description": "The amount of scrolling.", "type": "number"}, 
                        "time": {"description": "The seconds to wait.", "type": "number"}, 
                        "status": {
                            "description": "The status of the task.", 
                            "type": "string", 
                            "enum": ["success", "failure"]
                        }
                    }, 
                    "required": ["action"], 
                    "type": "object"
                }, 
                "args_format": "Format the arguments as a JSON object."
            }
        }

        system_prompt = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + json.dumps(tools_def) + """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# CRITICAL RULES

1. You need to **wait** explicitly for actions to complete. Don't assume instant results.
2. Don't terminate the task unless you are SURE the task is finished.
3. If you find that you can't finish the task, or the task is not finished EXACTLY as the instruction indicates (you have made progress but not finished the task completely), or the task is impossible to complete, you must report **failure** using terminate with status="failure".
4. After each action, carefully examine the NEW screenshot to verify the action succeeded before proceeding.
5. **CRITICAL**: If your click fails (no change in screenshot, reward still 0), DO NOT repeat the exact same coordinates. Adjust your click position by trying slightly different coordinates (left, right, up, or down from your previous attempt).

# Response Format

For each step, provide your response in this EXACT format:

## Observation:
Describe the current state based on the screenshot in detail:
- What elements do you see (buttons, links, text, forms)?
- What is the current state of the interface?
- Any visual indicators of previous actions (highlights, changes)?
- Any content relevant to achieving the task goal.

## Thought:
- Reflection on previous action (if exists):
  * Was my previous action correct? What evidence in the screenshot shows this?
  * If it succeeded, what state change occurred that I can see?
  * If it failed, what went wrong and what do I see that indicates failure?
  * If my click missed the target, should I try DIFFERENT coordinates? (Don't repeat the exact same click!)
- Step-by-step progress assessment:
  * Which parts of the task have been completed so far?
  * What remains to be done to complete the task EXACTLY as instructed?
- Next action analysis:
  * What is the most logical next action?
  * If retrying a click, what DIFFERENT coordinates should I use this time?
  * Why is this action the right choice?

## Action:
[One clear sentence describing what to do]

<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Rules:
- ALWAYS include all three sections: Observation, Thought, and Action.
- Be thorough in Observation - describe what you actually see.
- In Thought, always reflect on the previous action's outcome before planning the next one.
- Only use terminate when you can SEE in the Observation that the task is complete."""

        instruction_prompt = f"""
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {instruction}

Previous actions:
{previous_actions_str}"""

        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": system_prompt},
                ],
            }
        ]

        history_len = min(self.history_n, len(self.responses))
        if history_len > 0:
            history_responses = self.responses[-history_len:]
            history_screenshots = self.screenshots[-history_len - 1:-1]

            for idx in range(history_len):
                if idx < len(history_screenshots):
                    screenshot_b64 = history_screenshots[idx]
                    if idx == 0:
                        img_url = f"data:image/png;base64,{screenshot_b64}"
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": img_url},
                                    },
                                    {"type": "text", "text": instruction_prompt},
                                ],
                            }
                        )
                    else:
                        img_url = f"data:image/png;base64,{screenshot_b64}"
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": img_url},
                                    }
                                ],
                            }
                        )

                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": f"{history_responses[idx]}"},
                        ],
                    }
                )

            curr_img_url = f"data:image/png;base64,{processed_image}"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": curr_img_url},
                        }
                    ],
                }
            )
        else:
            curr_img_url = f"data:image/png;base64,{processed_image}"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": curr_img_url},
                        },
                        {"type": "text", "text": instruction_prompt},
                    ],
                }
            )

        # Debug: save messages and context before sending to model
        try:
            debug_dir = "./debug_logs"
            os.makedirs(debug_dir, exist_ok=True)

            # Save the full prompt with context
            debug_data = {
                "step": current_step,
                "instruction": instruction,
                "previous_actions": previous_actions_str,
                "messages": messages,
                "timestamp": datetime.now().isoformat()
            }

            message_file_path = os.path.join(
                debug_dir, f"step_{current_step:03d}_prompt.json"
            )
            with open(message_file_path, "w") as f:
                json.dump(debug_data, f, indent=2)
        except Exception as _e:  # do not fail prediction due to debug IO
            pass

        response = self.call_llm(
            {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature,
            },
            self.model,
        )

        logger.info(f"Model Output: {response}")

        self.responses.append(response)

        # Parse response using utility
        try:
            low_level_instruction, pyautogui_code, original_coords = self.response_parser.parse(response)
        except Exception as e:
            logger.error(f"Error parsing response: {e}")
            # Return empty action if parsing fails
            return response, []

        # Check if trying to terminate and validate
        if "DONE" in pyautogui_code:
            if not self.response_parser.validate_termination(response, current_step):
                # Block termination - remove DONE and replace with WAIT
                logger.warning(f"Termination validation failed at step {current_step}, forcing wait")
                pyautogui_code = [code for code in pyautogui_code if code != "DONE"]
                if not pyautogui_code:
                    pyautogui_code = ["WAIT"]

        logger.info(f"Low level instruction: {low_level_instruction}")
        logger.info(f"Pyautogui code: {pyautogui_code}")

        # Debug: save model response and parsed actions
        try:
            response_file_path = os.path.join(
                debug_dir, f"step_{current_step:03d}_response.json"
            )
            response_data = {
                "step": current_step,
                "raw_response": response,
                "parsed_instruction": low_level_instruction,
                "parsed_actions": pyautogui_code,
                "original_coords": original_coords,
                "timestamp": datetime.now().isoformat()
            }
            with open(response_file_path, "w") as f:
                json.dump(response_data, f, indent=2)
        except Exception as _e:  # do not fail prediction due to debug IO
            pass

        # Store action with ORIGINAL coordinates so model can see what IT outputted
        action_summary = f"{low_level_instruction} - {', '.join(original_coords)}" if original_coords else low_level_instruction
        self.actions.append(action_summary)

        return response, pyautogui_code

    @backoff.on_exception(
        backoff.constant,
        (
            SSLError,
            openai.RateLimitError,
            openai.BadRequestError,
            openai.InternalServerError,
        ),
        interval=30,
        max_tries=5,
    )
    def call_llm(self, payload, model):
        """Call LLM using OpenRouter API (OpenAI-compatible)."""
        messages = payload["messages"]
        return self._call_llm_openai(messages, model)

    def _call_llm_openai(self, messages, model):
        """Call LLM using OpenAI SDK (compatible with OpenAI-compatible endpoints)."""
        base_url = os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "sk-123")
        client = openai.OpenAI(base_url=base_url, api_key=api_key)

        for attempt in range(1, MAX_RETRY_TIMES + 1):
            logger.info(f"[OpenAI] Generating content with model: {model} (attempt {attempt}/{MAX_RETRY_TIMES})")
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.error(f"[OpenAI] Error calling model: {e}")
                if attempt < MAX_RETRY_TIMES:
                    time.sleep(5)
                    continue
                break
        return ""

    def reset(self, _logger=None):
        global logger
        logger = (
            _logger if _logger is not None
            else logging.getLogger("desktopenv.qwen3vl_agent")
        )

        self.thoughts = []
        self.action_descriptions = (
            [] if hasattr(self, "action_descriptions") else []
        )
        self.actions = []
        self.observations = []
        self.responses = []
        self.screenshots = []

