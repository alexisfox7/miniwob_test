import base64
import json
import logging
import time
import os
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Tuple

from http import HTTPStatus
import dashscope
from dashscope import MultiModalConversation
import backoff
import openai
from PIL import Image
from requests.exceptions import SSLError
from google.api_core.exceptions import (
    InvalidArgument,
    ResourceExhausted,
    InternalServerError,
    BadRequest,
)
from agents.qwen_vl_utils import smart_resize


logger = None

MAX_RETRY_TIMES = 5


def encode_image(image_content):
    return base64.b64encode(image_content).decode("utf-8")


def process_image(image_bytes):
    """
    Process an image for Qwen VL models.
    Pads to multiple of 32 to avoid aspect ratio distortion.
    """
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size

    # pad to nearest multiple of 32 instead of stretching
    factor = 32
    padded_width = ((width + factor - 1) // factor) * factor
    padded_height = ((height + factor - 1) // factor) * factor

    # only pad if needed
    if padded_width != width or padded_height != height:
        # create new image with padding
        padded_image = Image.new('RGB', (padded_width, padded_height), color=(0, 0, 0))
        # paste original in top-left
        padded_image.paste(image, (0, 0))
        image = padded_image

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    processed_bytes = buffer.getvalue()

    return base64.b64encode(processed_bytes).decode("utf-8")


class Qwen3VLAgent:

    def __init__(
        self,
        platform: str = "ubuntu",
        model: str = "qwen3-vl",
        max_tokens: int = 32768,
        top_p: float = 0.9,
        temperature: float = 0.0,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 4,
        add_thought_prefix: bool = False,
        coordinate_type: str = "relative",
        api_backend: str = "dashscope",  # "openai" or "dashscope"
        enable_thinking: bool = False,  # enable thinking mode for dashscope
        thinking_budget: int = 32768,  # token budget for reasoning
        enable_structured_thoughts: bool = False,  # enable observation -> thought -> action format
        enable_explicit_reflection: bool = False,  # use more directive prompt for failure detection
        skip_historical_screenshots: bool = False,  # only show current screenshot, not historical ones
        disable_history: bool = False,  # EXPERIMENT: completely disable history, each step is fresh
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
        self.api_backend = api_backend
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget
        self.enable_structured_thoughts = enable_structured_thoughts
        self.enable_explicit_reflection = enable_explicit_reflection
        self.skip_historical_screenshots = skip_historical_screenshots
        self.disable_history = disable_history

        assert action_space in ["pyautogui"], "Invalid action space"
        assert observation_type in ["screenshot"], "Invalid observation type"
        assert api_backend in ["openai", "dashscope"], "Invalid API backend, must be 'openai' or 'dashscope'"

        self.thoughts = []
        self.actions = []
        self.action_coordinates = []  # Store coordinates for each action
        self.observations = []
        self.responses = []
        self.screenshots = []

    def predict(self, instruction: str, obs: Dict) -> List:
        """
        Predict the next action(s) based on the current observation.
        Returns (response, pyautogui_code).
        """
        screenshot_bytes = obs["screenshot"]

        image = Image.open(BytesIO(screenshot_bytes))
        width, height = image.size
        print(f"Original screen resolution: {width}x{height}")

        processed_image = process_image(screenshot_bytes)
        processed_img = Image.open(
            BytesIO(base64.b64decode(processed_image))
        )
        processed_width, processed_height = processed_img.size
        print(
            "Processed image resolution: "
            f"{processed_width}x{processed_height}"
        )

        # DISABLE_HISTORY: Skip storing screenshot if history is disabled
        if not self.disable_history:
            self.screenshots.append(processed_image)

        # Use step_counter instead of len(self.actions) so it works with disable_history
        current_step = self.step_counter
        history_start_idx = max(0, current_step - self.history_n)

        # DISABLE_HISTORY: Skip computing previous actions if history is disabled
        if self.disable_history:
            previous_actions_str = "None"
        else:
            # get previous actions text with coordinates
            previous_actions = []
            for i in range(history_start_idx, current_step):
                if i < len(self.actions):
                    action_desc = self.actions[i]
                    # Add coordinates if available
                    if i < len(self.action_coordinates) and self.action_coordinates[i]:
                        coords = self.action_coordinates[i]
                        action_desc = f"{action_desc} at coordinates {coords}"
                    previous_actions.append(f"Step {i+1}: {action_desc}")
            previous_actions_str = (
                "\n".join(previous_actions) if previous_actions else "None"
            )

        # Determine screen resolution description based on coordinate type
        if self.coordinate_type == "absolute":
            resolution_line = f"* The screen's resolution is {processed_width}x{processed_height}. Use pixel coordinates."
        else:
            resolution_line = "* The screen's resolution is 1000x1000. Use coordinates in the 0-999 range."

        description_prompt_lines = [
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.",
            resolution_line,
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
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
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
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

        # build system prompt based on structured thoughts setting
        if self.enable_structured_thoughts:
            if self.enable_explicit_reflection:
                # More explicit/directive prompt for better failure detection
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

# Response Format

For each step, provide your response in this EXACT format:

## Observation:
Describe the current state based on the screenshot in detail:
- What elements do you see (buttons, links, text, forms)?
- What is the current state of the interface?
🚨 CRITICAL - READ THIS CAREFULLY 🚨

**PURPLE CIRCLE/DOT IS JUST A POSITION MARKER - IT DOES NOT MEAN SUCCESS!**

❌ WRONG THINKING (DO NOT DO THIS):
"I see a purple circle around the 'nam' link. The visual indicator confirms the action was performed correctly. Task complete!"
"Since the goal was to click on 'nam' and the visual indicator confirms this action has been performed correctly, there are no further steps required."

✅ CORRECT THINKING (DO THIS):
"I see a purple dot near the 'nam' link in the previous screenshot. Let me check if the PAGE STATE CHANGED:
- Previous screenshot: Shows 'nam' link, purple dot visible
- Current screenshot: Shows 'nam' link, page looks IDENTICAL
- Conclusion: The page did NOT change, which means my click FAILED to activate the link. I need to try again with adjusted coordinates."

**THE ONLY WAY TO CONFIRM SUCCESS:**
1. Compare previous screenshot vs current screenshot
2. Look for ACTUAL CHANGES: new page loaded, link color changed, dialog appeared, etc.
3. Purple circle near target + NO state change = FAILED CLICK (you missed by a few pixels)

**FORBIDDEN PHRASES - NEVER SAY THESE:**
❌ "visual indicator confirms that this action has been performed correctly"
❌ "the purple circle shows the task is complete"
❌ "the visual indicator shows success"
❌ "since I can see the purple circle around [target], the action succeeded"

- Has the page state ACTUALLY changed from the previous screenshot?
  * New page loaded? Links changed color? Dialog appeared? Form submitted?
  * If NO visible change = previous action FAILED regardless of purple circle position
- Any content relevant to achieving the task goal.

## Thought:

CRITICAL: You MUST analyze your previous action before planning the next one.

If this is NOT the first step, you MUST answer these questions:

1. WHAT DID I DO LAST?
   - State the EXACT action you took (e.g., "I clicked at coordinates [X, Y]")
   - Look at your previous response in the conversation history
   - Write out the exact coordinates: "My last click was at [X, Y]"

2. WHERE DID MY CLICK LAND? (LOOK AT PURPLE DOT!)
   - **Look at the PREVIOUS screenshot for a small PURPLE DOT/CIRCLE - this shows where you actually clicked**
   - Describe the purple dot's position relative to the target element
   - Example: "The purple dot is 20 pixels to the left of the link I wanted to click"
   - Calculate the offset you need to correct: "I need to move right by ~20 pixels"

3. DID IT WORK? (MANDATORY STATE CHANGE CHECK!)
   - **🚨 FORBIDDEN: You may NOT say "visual indicator confirms success" 🚨**
   - **🚨 FORBIDDEN: Purple circle does NOT mean the action worked! 🚨**

   **MANDATORY CHECKLIST - Answer these explicitly:**
   a) "Looking at the PREVIOUS screenshot, what did I see?" [describe]
   b) "Looking at the CURRENT screenshot, what do I see?" [describe]
   c) "What is DIFFERENT between them?" [list specific changes OR say "NOTHING CHANGED"]
   d) "Did the page state change?" [YES with evidence / NO]

   **If NOTHING CHANGED = CLICK FAILED!**
   - Previous screenshot: same page, same elements, purple dot visible
   - Current screenshot: same page, same elements (maybe new purple dot)
   - Diagnosis: NO state change = my click MISSED the target element

   **Examples of what STATE CHANGE looks like:**
   ✅ "Previous: 'Home' link in black. Current: 'Home' link in purple (visited color) = SUCCESS"
   ✅ "Previous: Login form visible. Current: Dashboard page loaded = SUCCESS"
   ✅ "Previous: No dialog. Current: Alert dialog appeared = SUCCESS"
   ❌ "Previous: 'nam' link visible. Current: 'nam' link visible, looks identical = FAILED"

   **Common mistake:** "I see a purple circle around the link, so it must have worked" ❌ WRONG!
   **Correct thinking:** "I see a purple dot near the link, but the page looks identical = my click missed by a few pixels" ✅

3. 🚨🚨🚨 COORDINATE REPETITION IS ABSOLUTELY FORBIDDEN 🚨🚨🚨

   **CRITICAL: YOU ARE STUCK IN A LOOP! READ THIS CAREFULLY!**

   - Look at your conversation history above RIGHT NOW
   - What were the EXACT coordinates you used in your last attempt? WRITE THEM DOWN: [___, ___]
   - What coordinates are you about to output? WRITE THEM DOWN: [___, ___]
   - **CALCULATE THE DIFFERENCE:** New_X - Old_X = ___ , New_Y - Old_Y = ___
   - **ARE THEY THE SAME?** If difference is less than 15 pixels in EITHER direction = YOU'RE REPEATING!

   🛑 IF YOU'RE ABOUT TO USE COORDINATES WITHIN 15 PIXELS OF YOUR LAST ATTEMPT = STOP IMMEDIATELY!

   **WHY YOU'RE STUCK:**
   - You clicked [813, 392] → it failed
   - You analyzed it correctly
   - But then you output [813, 392] AGAIN ← THIS IS THE PROBLEM!
   - The model converts both to the same pixel location (130, 82)
   - You must output DRASTICALLY DIFFERENT coordinates!

   **MANDATORY COORDINATE VARIATION - NO EXCEPTIONS:**
   - If previous click at [813, 392] failed → try [795, 392] or [830, 392] or [813, 410]
   - MINIMUM change required: 15-25 pixels in at least ONE direction
   - Try clicking 20 pixels LEFT: [old_x - 20, old_y]
   - Try clicking 20 pixels RIGHT: [old_x + 20, old_y]
   - Try clicking 20 pixels UP: [old_x, old_y - 20]
   - Try clicking 20 pixels DOWN: [old_x, old_y + 20]
   - DOCUMENT: "Previous [X1, Y1] → New [X2, Y2] → Difference: [X2-X1, Y2-Y1] pixels"

4. WHAT DIFFERENT COORDINATES WILL I USE?
   - **Step 1:** Previous coordinates: [write exact numbers]
   - **Step 2:** Purple marker offset: [e.g., "marker is 20 pixels left of target"]
   - **Step 3:** Calculate new coordinates with offset:
     * If marker is left of target → add 15-25 to X
     * If marker is right of target → subtract 15-25 from X
     * If marker is above target → add 15-25 to Y
     * If marker is below target → subtract 15-25 from Y
   - **Step 4:** New coordinates: [MUST be 15+ pixels different]
   - **Step 5:** Verify difference: X_diff = [calc], Y_diff = [calc]
   - **Step 6:** Is |X_diff| > 10 OR |Y_diff| > 10? If NO, add more offset!
   - **Step 7:** Reasoning: "Moving from [old] to [new] because marker shows I was [offset] from target"

Then plan your next action:
- What is the most logical next action?
- How is this NUMERICALLY different from what I just tried? (state the coordinate difference)
- Based on the purple marker, why will this specific location work better?

## Action:
[One clear sentence describing what to do]

<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

STRICT RULES - VIOLATION MEANS FAILURE:
- ALWAYS include all three sections: Observation, Thought, and Action.
- In Observation, you MUST look for purple circle/dot markers showing your previous click positions
- In Thought, you MUST explicitly answer the mandatory checklist questions (a, b, c, d)
- In Thought, you MUST explicitly reflect on the previous action if one exists
- In Thought, you MUST analyze the purple marker's position relative to the target
- In Thought, you MUST write out: "Previous coordinates: [X, Y]" and "New coordinates: [A, B]"
- In Thought, you MUST explain how you used the purple marker to calculate the offset

🚨 FORBIDDEN PHRASES - AUTOMATIC FAILURE IF YOU SAY THESE 🚨
- NEVER say: "visual indicator confirms that this action has been performed correctly"
- NEVER say: "the purple circle shows the task is complete"
- NEVER say: "since the visual indicator confirms" or "the visual indicator shows success"
- NEVER say: "there are no further steps required" unless you explicitly verified STATE CHANGE
- You MUST use state change evidence to determine success, NOT purple circle presence

⚠️ PURPLE CIRCLE IS NOT A SUCCESS INDICATOR ⚠️
- **NEVER assume a purple circle/dot means success!**
- Purple circle = "this is where I clicked" (position marker only)
- Success = "the page state changed" (new page, color change, dialog, etc.)
- **If you see purple circle BUT no state change = FAILED CLICK (you missed by a few pixels)**
- You must explicitly check: "Did anything change?" not "Is there a purple circle?"

🚨🚨🚨 COORDINATE REPETITION = AUTOMATIC FAILURE 🚨🚨🚨

**YOU ARE CURRENTLY STUCK IN A LOOP - BREAK FREE NOW!**

FORBIDDEN PATTERNS (these will cause immediate failure):
❌ Previous: [813, 392] → Next: [813, 392] ← SAME EXACT COORDINATES
❌ Previous: [813, 392] → Next: [810, 395] ← TOO SIMILAR (< 10 pixel change)
❌ Previous: [813, 392] → Next: [820, 392] ← TOO SIMILAR (< 10 pixel change)
❌ Previous: [813, 392] → Next: [813, 400] ← TOO SIMILAR (< 10 pixel change)

REQUIRED PATTERNS (minimum acceptable variation):
✅ Previous: [813, 392] → Next: [795, 392] ← GOOD (18 pixel change in X)
✅ Previous: [813, 392] → Next: [830, 392] ← GOOD (17 pixel change in X)
✅ Previous: [813, 392] → Next: [813, 410] ← GOOD (18 pixel change in Y)
✅ Previous: [813, 392] → Next: [830, 410] ← EXCELLENT (change in both)

**MANDATORY VERIFICATION BEFORE OUTPUTTING:**
Before you output any coordinates, CALCULATE:
1. X_difference = |New_X - Previous_X|
2. Y_difference = |New_Y - Previous_Y|
3. IF X_difference < 15 AND Y_difference < 15 → STOP! Change coordinates more!
4. ONLY output if X_difference ≥ 15 OR Y_difference ≥ 15

**ESCAPE THE LOOP:**
- You MUST try coordinates at least 15-25 pixels away in at least ONE direction
- Use the purple marker to guide you, then ADD OFFSET
- EVERY retry must use DIFFERENT coordinates (15+ pixels away)
- Repeating similar coordinates will cause automatic failure

⚠️ STATE CHANGE IS THE ONLY SUCCESS METRIC ⚠️
- If you don't see any change in the screenshot, your previous action FAILED - try different coordinates
- Only use terminate when you can SEE in the Observation that the task is complete (state changed to goal state)"""
            else:
                # Original structured thoughts prompt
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
        else:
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

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""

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

        # EXPERIMENT MODE: Completely disable history for testing
        if self.disable_history:
            # Each step is completely fresh - no history, no previous actions
            curr_img_url = f"data:image/png;base64,{processed_image}"
            fresh_instruction = f"""
Please generate the next move according to the UI screenshot and instruction.

Instruction: {instruction}

This is step {current_step + 1}. Each step is independent - just focus on achieving the goal."""
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": curr_img_url},
                        },
                        {"type": "text", "text": fresh_instruction},
                    ],
                }
            )
        else:
            # Normal mode: Include history
            history_len = min(self.history_n, len(self.responses))
            if history_len > 0:
                history_responses = self.responses[-history_len:]
                history_screenshots = self.screenshots[-history_len - 1:-1]

                if self.skip_historical_screenshots:
                    # When skipping historical screenshots, put history summary first, then current state
                    history_summary = f"""Here is the conversation history:

Previous actions:
{previous_actions_str}

My previous responses were:"""
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": history_summary},
                            ],
                        }
                    )

                    # Add all historical assistant responses
                    for idx in range(history_len):
                        messages.append(
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "text", "text": f"{history_responses[idx]}"},
                                ],
                            }
                        )

                    # Now add current screenshot with instruction
                    curr_img_url = f"data:image/png;base64,{processed_image}"
                    current_prompt = f"""This is the current screenshot.

{instruction_prompt}

⚠️ IMPORTANT: Look at your previous responses above. If you already tried clicking somewhere and it didn't work, you MUST use DIFFERENT coordinates this time (at least 10-20 pixels away from your previous attempt).

Based on your previous attempts shown above and the current screenshot, generate the next action with NEW coordinates if retrying."""
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": curr_img_url},
                                },
                                {"type": "text", "text": current_prompt},
                            ],
                        }
                    )
                else:
                    # Original behavior: include screenshots in history
                    for idx in range(history_len):
                        # Build user message
                        if idx == 0:
                            # First historical user message includes instruction
                            if idx < len(history_screenshots):
                                screenshot_b64 = history_screenshots[idx]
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
                            # Subsequent historical user messages
                            if idx < len(history_screenshots):
                                screenshot_b64 = history_screenshots[idx]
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

                        # Always add assistant response
                        messages.append(
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "text", "text": f"{history_responses[idx]}"},
                                ],
                            }
                        )

                    # Add current screenshot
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
                # No history - first step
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
                "screen_dimensions": {
                    "original": f"{width}x{height}",
                    "processed": f"{processed_width}x{processed_height}"
                },
                "timestamp": datetime.now().isoformat()
            }

            message_file_path = os.path.join(
                debug_dir, f"step_{current_step:03d}_prompt.json"
            )
            with open(message_file_path, "w") as f:
                json.dump(debug_data, f, indent=2)

            logger.debug(f"Saved prompt to {message_file_path}")
        except Exception as e:
            logger.warning(f"Failed to save debug prompt: {e}")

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

        logger.info(f"Qwen3VL Output: {response}")

        # DISABLE_HISTORY: Skip storing response if history is disabled
        if not self.disable_history:
            self.responses.append(response)

        low_level_instruction, pyautogui_code, original_coords = self.parse_response(
            response,
            width,
            height,
            processed_width,
            processed_height,
        )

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
                "original_coordinates": original_coords,  # Store original 0-999 coords
                "timestamp": datetime.now().isoformat()
            }
            with open(response_file_path, "w") as f:
                json.dump(response_data, f, indent=2)

            logger.debug(f"Saved response to {response_file_path}")
        except Exception as e:
            logger.warning(f"Failed to save debug response: {e}")

        logger.info(f"Low level instruction: {low_level_instruction}")
        logger.info(f"Pyautogui code: {pyautogui_code}")

        # DISABLE_HISTORY: Skip storing actions/coordinates if history is disabled
        if not self.disable_history:
            # Use ORIGINAL coordinates (0-999 range) for tracking, not converted pixel coords
            # This ensures the model sees coordinates in the same space it outputs them
            self.actions.append(low_level_instruction)
            self.action_coordinates.append(original_coords)

        # Increment step counter for next iteration (works with or without history)
        self.step_counter += 1

        return response, pyautogui_code

    def parse_response(
        self,
        response: str,
        original_width: int = None,
        original_height: int = None,
        processed_width: int = None,
        processed_height: int = None,
    ) -> Tuple[str, List[str], List[int]]:
        """
        Parse LLM response and convert it to low level action and pyautogui code.
        Returns: (low_level_instruction, pyautogui_code, original_coords)
        where original_coords are the coordinates in the 0-999 range before conversion
        """
        low_level_instruction = ""
        pyautogui_code: List[str] = []
        original_coords: List[int] = None  # Track original coords before conversion

        if response is None or not response.strip():
            return low_level_instruction, pyautogui_code, original_coords

        def adjust_coordinates(x: float, y: float) -> Tuple[int, int]:
            if not (original_width and original_height):
                return int(x), int(y)
            if self.coordinate_type == "absolute":
                # scale from processed pixels to original
                if processed_width and processed_height:
                    x_scale = original_width / processed_width
                    y_scale = original_height / processed_height
                    return int(x * x_scale), int(y * y_scale)
                return int(x), int(y)
            # relative: scale from 0..999 grid
            x_scale = original_width / 999
            y_scale = original_height / 999
            return int(x * x_scale), int(y * y_scale)

        def process_tool_call(json_str: str) -> None:
            nonlocal original_coords  # Allow modification of outer scope variable
            try:
                tool_call = json.loads(json_str)
                if tool_call.get("name") == "computer_use":
                    args = tool_call["arguments"]
                    action = args["action"]

                    if action == "left_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            # Store original coordinates BEFORE conversion
                            original_coords = [int(x), int(y)]
                            adj_x, adj_y = adjust_coordinates(x, y)
                            pyautogui_code.append(f"pyautogui.click({adj_x}, {adj_y})")
                        else:
                            pyautogui_code.append("pyautogui.click()")

                    elif action == "right_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            # Store original coordinates BEFORE conversion
                            original_coords = [int(x), int(y)]
                            adj_x, adj_y = adjust_coordinates(x, y)
                            pyautogui_code.append(
                                f"pyautogui.rightClick({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.rightClick()")

                    elif action == "middle_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            # Store original coordinates BEFORE conversion
                            original_coords = [int(x), int(y)]
                            adj_x, adj_y = adjust_coordinates(x, y)
                            pyautogui_code.append(
                                f"pyautogui.middleClick({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.middleClick()")

                    elif action == "double_click":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            # Store original coordinates BEFORE conversion
                            original_coords = [int(x), int(y)]
                            adj_x, adj_y = adjust_coordinates(x, y)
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
                            adj_x, adj_y = adjust_coordinates(x, y)
                            pyautogui_code.append(
                                f"pyautogui.moveTo({adj_x}, {adj_y})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.moveTo(0, 0)")

                    elif action == "left_click_drag":
                        if "coordinate" in args:
                            x, y = args["coordinate"]
                            adj_x, adj_y = adjust_coordinates(x, y)
                            duration = args.get("duration", 0.5)
                            pyautogui_code.append(
                                f"pyautogui.dragTo({adj_x}, {adj_y}, duration={duration})"
                            )
                        else:
                            pyautogui_code.append("pyautogui.dragTo(0, 0)")
            except (json.JSONDecodeError, KeyError) as e:
                logger.error(f"Failed to parse tool call: {e}")

        lines = response.split("\n")
        inside_tool_call = False
        current_tool_call: List[str] = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.lower().startswith(("action:")):
                if not low_level_instruction:
                    low_level_instruction = line.split("Action:")[-1].strip()
                continue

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

            if line.startswith("{") and line.endswith("}"):
                try:
                    json_obj = json.loads(line)
                    if "name" in json_obj and "arguments" in json_obj:
                        process_tool_call(line)
                except json.JSONDecodeError:
                    pass

        if current_tool_call:
            process_tool_call("\n".join(current_tool_call))

        if not low_level_instruction and len(pyautogui_code) > 0:
            first_action = pyautogui_code[0]
            if first_action == "DONE":
                low_level_instruction = "Terminating task"
            elif first_action == "WAIT":
                low_level_instruction = "Waiting"
            elif "." in first_action:
                action_type = first_action.split(".", 1)[1].split("(", 1)[0]
                low_level_instruction = f"Performing {action_type} action"
            else:
                low_level_instruction = "Performing action"

        return low_level_instruction, pyautogui_code, original_coords


    @staticmethod
    def _to_dashscope_messages(messages):
        """
        Convert messages built for OpenAI compat into DashScope MultiModalConversation format.
        - "text" part  -> {"text": "..."}
        - "image_url"  -> {"image": "<url-or-data-uri>"}
        - "video_url"  -> {"video": "<url-or-data-uri>"}
        """
        ds_msgs = []
        for m in messages:
            role = m.get("role", "")
            parts = m.get("content", [])
            ds_content = []
            for p in parts:
                ptype = p.get("type")
                if ptype == "text":
                    ds_content.append({"text": p.get("text", "")})
                elif ptype == "image_url":
                    url = (p.get("image_url") or {}).get("url", "")
                    # DashScope accepts http(s), file://, or data:image/*; keep as-is
                    ds_content.append({"image": url})
                elif ptype == "video_url":
                    url = (p.get("video_url") or {}).get("url", "")
                    ds_content.append({"video": url})
                else:
                    # If you ever pass raw assistant strings (no parts), tolerate it
                    if isinstance(p, str):
                        ds_content.append({"text": p})
            # Also tolerate plain-string content (rare)
            if not ds_content and isinstance(m.get("content"), str):
                ds_content = [{"text": m["content"]}]
            ds_msgs.append({"role": role, "content": ds_content})
        return ds_msgs

    @staticmethod
    def _extract_text_from_dashscope_response(resp):
        """Join all 'text' parts from the first choice, including reasoning if present."""
        if hasattr(resp, "output"):
            out = resp.output
        else:
            out = resp.get("output") if isinstance(resp, dict) else None
        if not out:
            return None
        choices = getattr(out, "choices", None) if not isinstance(out, dict) else out.get("choices")
        if not choices:
            return None
        msg = getattr(choices[0], "message", None) if not isinstance(choices[0], dict) else choices[0].get("message")
        if not msg:
            return None
        content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content", [])
        if not content:
            return None
        
        # Extract reasoning content if present (for thinking models)
        reasoning_content = getattr(msg, "reasoning_content", None) if not isinstance(msg, dict) else msg.get("reasoning_content", None)
        
        content_text = "".join(part.get("text", "") for part in content if isinstance(part, dict) and "text" in part)
        
        # Format with thinking tags if reasoning exists
        if reasoning_content is not None:
            return f"<think>\n{reasoning_content}\n</think>\n\n{content_text}"
        else:
            return content_text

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
    def call_llm(self, payload, model):
        messages = payload["messages"]

        if self.api_backend == "openai":
            return self._call_llm_openai(messages, model)
        elif self.api_backend == "dashscope":
            return self._call_llm_dashscope(messages, model)
        else:
            raise ValueError(f"Unknown API backend: {self.api_backend}")

    def _call_llm_openai(self, messages, model):
        """Call LLM using OpenAI SDK (compatible with OpenAI-compatible endpoints)."""
        base_url = os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "sk-123")
        # Increase timeout to 15 minutes for thinking models that need more time
        client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=900.0)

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

    def _call_llm_dashscope(self, messages, model):
        """Call LLM using DashScope SDK."""
        dashscope.base_http_api_url = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/api/v1")
        dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "sk-123")

        # Convert message schema
        ds_messages = self._to_dashscope_messages(messages)

        # Retry loop
        last_err = None
        for attempt in range(1, MAX_RETRY_TIMES + 1):
            thinking_status = f" (thinking={self.enable_thinking})" if self.enable_thinking else ""
            logger.info(f"[DashScope] Generating content with model: {model}, thinking_status: {thinking_status} (attempt {attempt}/{MAX_RETRY_TIMES})")
            try:
                # Build API call parameters
                call_params = {
                    "model": model,
                    "messages": ds_messages,
                    "max_tokens": self.max_tokens,
                    # "temperature": self.temperature,
                    # "top_p": self.top_p,
                    "vl_high_resolution_images": True,
                }
                
                # Add thinking parameters if enabled
                if self.enable_thinking:
                    call_params["enable_thinking"] = True
                    call_params["thinking_budget"] = self.thinking_budget
                
                resp = MultiModalConversation.call(**call_params)

                if getattr(resp, "status_code", None) not in (None, HTTPStatus.OK):
                    code = getattr(resp, "code", "")
                    msg = getattr(resp, "message", "")
                    reqid = getattr(resp, "request_id", "")
                    logger.warning(f"[DashScope] non-OK response (id={reqid}): {code} {msg}")
                    last_err = RuntimeError(f"DashScope status {resp.status_code}: {code} {msg}")
                    time.sleep(1.5 * attempt)
                    continue

                text = self._extract_text_from_dashscope_response(resp)
                if not text:
                    raise ValueError("DashScope response has no text content")
                return text

            except Exception as e:
                last_err = e
                logger.error(f"[DashScope] call failed: {e}")
                if attempt < MAX_RETRY_TIMES:
                    time.sleep(1.5 * attempt)
                    continue
                break

        if last_err:
            raise last_err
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
        self.action_coordinates = []
        self.observations = []
        self.responses = []
        self.screenshots = []
        self.step_counter = 0  # Track steps independently of history


