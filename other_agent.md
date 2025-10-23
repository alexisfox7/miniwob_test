# Qwen3VL Agent Architecture - Extracted from OSWorld

**Exported on**: 2025-10-23
**Source Repository**: OSWorld (https://github.com/xlang-ai/OSWorld)
**Purpose**: Portable reference for implementing Qwen3VL-based GUI agents in other projects

---

## Table of Contents
1. [Agent Architecture Overview](#agent-architecture-overview)
2. [Core Agent Class](#core-agent-class)
3. [Prompt Engineering](#prompt-engineering)
4. [Response Parsing](#response-parsing)
5. [Episode Loop Structure](#episode-loop-structure)
6. [Termination Handling](#termination-handling)
7. [Key Insights & Improvements](#key-insights--improvements)

---

## Agent Architecture Overview

### High-Level Flow
```
1. Reset agent state (clear history)
2. Environment provides screenshot observation
3. Agent builds prompt with:
   - System prompt (tools definition)
   - History (last N screenshots + actions)
   - Current screenshot + instruction
4. Call LLM (OpenAI-compatible or DashScope API)
5. Parse response → extract action
6. Execute action in environment
7. Check if action is "DONE" → terminate
8. Otherwise, loop back to step 2
```

### State Management
The agent maintains:
- `screenshots`: List of base64-encoded processed images
- `actions`: List of action strings (for history context)
- `responses`: List of raw LLM responses
- `observations`: Not used in Qwen3VL implementation
- `thoughts`: Not used in Qwen3VL implementation

---

## Core Agent Class

### Initialization Parameters

```python
class Qwen3VLAgent:
    def __init__(
        self,
        platform: str = "ubuntu",              # OS platform
        model: str = "qwen3-vl",               # Model identifier
        max_tokens: int = 32768,               # Max output tokens
        top_p: float = 0.9,                    # Nucleus sampling
        temperature: float = 0.0,              # Sampling temperature
        action_space: str = "pyautogui",       # Only pyautogui supported
        observation_type: str = "screenshot",  # Only screenshot supported
        history_n: int = 4,                    # Number of historical steps to include
        add_thought_prefix: bool = False,      # Unused in current implementation
        coordinate_type: str = "relative",     # "relative" (0-999 grid) or "absolute" (pixels)
        api_backend: str = "dashscope",        # "openai" or "dashscope"
        enable_thinking: bool = False,         # Enable thinking mode (DashScope only)
        thinking_budget: int = 32768,          # Token budget for reasoning
    ):
```

### Key Methods

#### `predict(instruction: str, obs: Dict) -> Tuple[str, List[str]]`
Main prediction method that:
1. Processes screenshot to appropriate resolution
2. Builds conversation history (last `history_n` turns)
3. Constructs prompt with system message + user message
4. Calls LLM
5. Parses response into actions
6. Returns `(response_text, pyautogui_code_list)`

#### `reset(_logger=None)`
Clears all agent state:
```python
self.thoughts = []
self.actions = []
self.observations = []
self.responses = []
self.screenshots = []
```

#### `parse_response(response, original_width, original_height, processed_width, processed_height)`
Parses LLM output into executable pyautogui code:
- Extracts JSON from `<tool_call>` blocks
- Converts relative coordinates (0-999) to absolute pixels
- Returns `(low_level_instruction, pyautogui_code_list)`

---

## Prompt Engineering

### System Prompt Structure

The system prompt defines a **function-calling interface** using XML tags:

```python
system_prompt = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_def_json}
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
```

### Tool Definition

The `computer_use` function is defined with:

**Actions**:
- `key`: Press keys in sequence
- `type`: Type text
- `mouse_move`: Move cursor to (x, y)
- `left_click`: Click at (x, y)
- `left_click_drag`: Drag to (x, y)
- `right_click`: Right-click at (x, y)
- `middle_click`: Middle-click at (x, y)
- `double_click`: Double-click at (x, y)
- `scroll`: Scroll wheel
- `wait`: Wait for N seconds
- `terminate`: **End task** (with `status`: "success" or "failure")

**Important Parameters**:
- `coordinate`: `[x, y]` array for mouse actions
- `keys`: Array of key names for `key` action
- `text`: String for `type` action
- `pixels`: Scroll amount (positive = up, negative = down)
- `time`: Seconds to wait
- `status`: **"success" or "failure"** (for terminate only)

### Context Prompt

On each turn, the agent receives:

```python
instruction_prompt = f"""
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {instruction}

Previous actions:
{previous_actions_str}"""
```

Where `previous_actions_str` lists recent actions like:
```
Step 1: Click Firefox icon
Step 2: Type 'example.com'
...
```

### Conversation History Format

OSWorld uses a **sliding window** of the last `history_n` interactions:

```python
messages = [
    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},

    # First user turn (includes instruction)
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_0}"}},
        {"type": "text", "text": instruction_prompt}
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": response_0}]},

    # Subsequent turns (screenshot only)
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{screenshot_1}"}}
    ]},
    {"role": "assistant", "content": [{"type": "text", "text": response_1}]},

    # Current screenshot
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{current_screenshot}"}}
    ]},
]
```

**Key Design Choices**:
- Only the **first** user message contains the instruction text
- Subsequent user messages are **screenshot-only**
- This assumes the model retains instruction context across turns

---

## Response Parsing

### Expected Output Format

The agent expects:
```
Action: Click the Firefox icon

<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 300]}}
</tool_call>
```

### Parsing Logic

1. **Extract Action Description**:
   - Look for lines starting with `Action:`
   - Store the text after `Action:` as `low_level_instruction`

2. **Extract Tool Calls**:
   - Find content between `<tool_call>` and `</tool_call>`
   - Parse as JSON
   - Also handles standalone JSON lines (fallback)

3. **Convert to PyAutoGUI**:
   ```python
   if action == "left_click":
       coordinate = args["coordinate"]  # [x, y]
       adj_x, adj_y = adjust_coordinates(x, y)
       pyautogui_code.append(f"pyautogui.click({adj_x}, {adj_y})")

   elif action == "terminate":
       pyautogui_code.append("DONE")  # ← Note: status is ignored!
   ```

### Coordinate Adjustment

The agent supports two coordinate systems:

**Relative (default)**:
```python
# Model outputs coordinates in 0-999 grid
# Convert to actual screen resolution
x_scale = original_width / 999
y_scale = original_height / 999
adj_x = int(x * x_scale)
adj_y = int(y * y_scale)
```

**Absolute**:
```python
# Model outputs coordinates in processed image resolution
# Scale to original screen resolution
x_scale = original_width / processed_width
y_scale = original_height / processed_height
adj_x = int(x * x_scale)
adj_y = int(y * y_scale)
```

---

## Episode Loop Structure

### Main Execution Loop
From `lib_run_single.py`:

```python
def run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores):
    # 1. Reset agent and environment
    agent.reset(runtime_logger)
    env.reset(task_config=example)

    # 2. Wait for environment to be ready
    time.sleep(60)

    # 3. Get initial observation
    obs = env._get_obs()  # Returns {"screenshot": bytes}

    done = False
    step_idx = 0
    env.controller.start_recording()

    # 4. Episode loop
    while not done and step_idx < max_steps:
        # 4a. Agent predicts actions
        response, actions = agent.predict(instruction, obs)

        # 4b. Execute each action
        for action in actions:
            logger.info("Step %d: %s", step_idx + 1, action)

            # Execute action in environment
            obs, reward, done, info = env.step(action, args.sleep_after_execution)

            # Log results
            logger.info("Reward: %.2f", reward)
            logger.info("Done: %s", done)

            # Save trajectory
            save_screenshot_and_trajectory(...)

            # Check if episode terminated
            if done:
                logger.info("The episode is done.")
                break

        step_idx += 1

    # 5. Post-episode evaluation
    time.sleep(20)  # Wait for UI to settle
    result = env.evaluate()  # Runs environment-specific evaluation
    logger.info("Result: %.2f", result)
    scores.append(result)
```

### Key Loop Characteristics

1. **No In-Loop Evaluation**: Agent doesn't see reward during episode
2. **Termination Trigger**: `done=True` when action is `"DONE"` or `"FAIL"`
3. **Post-Episode Wait**: 20-second delay before evaluation
4. **Max Steps**: Default 15 steps (configurable)

---

## Termination Handling

### Current Implementation (WEAK)

**In Agent** (`qwen3vl_agent.py:469-470`):
```python
elif action == "terminate":
    pyautogui_code.append("DONE")
    # NOTE: args["status"] is IGNORED
```

**In Environment** (inferred from loop):
```python
if action == "DONE":
    done = True
    # Episode ends immediately
```

**In Evaluation**:
```python
# After episode ends
time.sleep(20)  # Let UI settle
result = env.evaluate()  # Checks actual task completion
# Result is 1.0 (success) or 0.0 (failure)
```

### Critical Issue: Hallucinated Success

**Problem Flow**:
```
Step 1: Agent clicks button
Step 2: Agent outputs terminate with status="success"
        → Episode ends (done=True)
        → Evaluation runs
        → Returns 0.0 (task not actually complete)
        → Agent never gets to retry
```

**Why It Happens**:
1. Agent has **no reward feedback** during episode
2. Prompt doesn't emphasize verification
3. No architectural safeguard against early termination
4. `status` parameter exists but is **not used**

---

## Key Insights & Improvements

### What OSWorld Does RIGHT (Learn From This!)

#### 1. **Strong Prompt Engineering (OpenCUA Agent)**

The OpenCUA agent uses **much better termination prompts** than basic Qwen3VL:

```python
# From mm_agents/opencua/prompts.py line 27
"""
Don't terminate the task unless you are sure the task is finished.
If you find that you can't finish the task, or the task is not finished
exactly as the instruction indicates (you have made progress but not
finished the task completely), or the task is impossible to complete,
you must report **failure**.
"""
```

**Why This Works**:
- ✅ **"unless you are sure"** - Creates hesitation before terminating
- ✅ **"exactly as the instruction indicates"** - Sets strict completion bar
- ✅ **"made progress but not finished completely"** - Distinguishes partial vs complete
- ✅ **"must report failure"** - Clear instruction for stuck states
- ✅ **Explicit wait instructions** - "wait explicitly for installation, website loading"

#### 2. **Structured Thinking Process (L2/L3 Prompts)**

OSWorld's better agents use **mandatory thought sections**:

```python
# L3 format (most detailed)
"""
## Observation:
{detailed screenshot analysis}

## Thought:
- Reflection on the task when there is previous action:
    - Consider the correctness of previous action and its outcomes
    - If the previous action was correct, describe the change in state
    - If the previous action was incorrect, reflect on what went wrong
- Step by Step Progress Assessment:
    - Analyze what parts of the task have been completed
    - Make a plan on how to complete the task
- Next Action Prediction:
    - Propose the most logical next action and state the reason

## Action:
{one sentence action}

## Code:
{pyautogui code}
"""
```

**Why This Prevents Hallucination**:
- ✅ Forces agent to **reflect on previous action outcomes**
- ✅ Requires **explicit state change analysis** after each action
- ✅ Demands **verification** that previous action worked
- ✅ Makes agent **think step-by-step** rather than rushing to DONE

#### 3. **Multi-Level Prompting System**

OSWorld uses 3 levels of reasoning depth:

- **L1 (Action only)**: Minimal, prone to errors
- **L2 (Thought + Action)**: Forces reasoning about next step
- **L3 (Observation + Thought + Action)**: Forces visual verification

**For your agent, use L3 prompting:**

```python
# Step 5:
## Observation:
The terminal shows the command completed successfully. I can see the output
"Installation complete" in green text. The prompt has returned to ubuntu@...

## Thought:
- Previous action reflection: The installation command I ran in step 4 has
  finished successfully as evidenced by the "Installation complete" message.
- Progress: I have now completed steps 1-4 (open terminal, navigate to dir,
  run install). The task requires me to verify the installation worked.
- Next action: I should run the verification command to confirm installation.

## Action:
Run 'dpkg -l | grep package-name' to verify installation

## Code:
```python
pyautogui.write('dpkg -l | grep package-name')
pyautogui.press('enter')
```
```

#### 4. **Explicit Wait Instructions**

```python
"""
You need to **wait** explicitly for installation, waiting website loading
or running commands to finish.
"""
```

This prevents agents from:
- ❌ Clicking → immediately claiming DONE
- ❌ Running command → not waiting for result → claiming DONE
- ❌ Starting browser → not waiting for page load → claiming DONE

### What Qwen3VL Basic Prompt Does POORLY (Don't Use This)

1. **No Termination Warning**: Just says "If finishing, use action=terminate"
2. **No Verification Requirement**: Doesn't ask agent to check results
3. **No Reflection Step**: Agent doesn't analyze if previous actions worked
4. **Status Ignored**: The `status` parameter is parsed but never checked in code
5. **No Wait Emphasis**: Doesn't warn about waiting for actions to complete

### How to Fix Your Agent's Premature Termination

#### 1. **Use OpenCUA-Style System Prompt (RECOMMENDED)**

Replace your basic prompt with this battle-tested version:

```python
system_prompt = """
You are a GUI agent. You are given a task, a screenshot of the screen and your previous
interactions with the computer. You need to perform a series of actions to complete the task.

CRITICAL RULES:
1. You need to **wait** explicitly for installation, website loading or running commands to finish.
2. Don't terminate the task unless you are SURE the task is finished.
3. If you find that you can't finish the task, or the task is not finished EXACTLY as the
   instruction indicates (you have made progress but not finished the task completely),
   or the task is impossible to complete, you must report **failure**.

For each step, provide your response in this format:

# Step: {step_number}
## Observation:
- Describe the current computer state based on the full screenshot in detail
- Application Context: active app, window, layout
- Key Elements: buttons, fields, dialogs, notifications, loading states
- Any content relevant to achieving the task goal

## Thought:
- Reflection on previous action (if exists):
  * Was my previous action correct? What evidence shows this?
  * If it succeeded, what state change occurred?
  * If it failed, what went wrong?
- Step by Step Progress Assessment:
  * Which parts of the task are completed?
  * Make a plan to finish based on history and current screenshot
- Next Action Analysis:
  * List possible next actions
  * Evaluate options and choose the most logical one
  * Explain why this action is best

## Action:
{one sentence describing the action clearly}

## Code:
```python
{pyautogui code or computer.terminate(status="success"/"failure")}
```
"""
```

**Why This Works Better**:
- ✅ Forces **Observation** step - agent must describe what it sees
- ✅ Requires **Thought** with reflection on previous action outcomes
- ✅ Emphasizes **waiting** for actions to complete
- ✅ Sets high bar: "EXACTLY as the instruction indicates"
- ✅ Distinguishes partial progress from completion

#### 2. **Parse and Validate the Thought Section**

Don't just parse the code - also validate the thought process:

```python
def parse_response(self, response, step_num):
    # Extract sections
    observation = extract_section(response, "## Observation:")
    thought = extract_section(response, "## Thought:")
    action = extract_section(response, "## Action:")
    code = extract_code_block(response)

    # If agent wants to terminate, check thought quality
    if "terminate" in code.lower() and "success" in code.lower():
        # Verify thought mentions completion evidence
        verification_keywords = [
            "task is complete",
            "all requirements met",
            "verified that",
            "can see that",
            "confirms",
            "successfully completed"
        ]

        has_evidence = any(kw in thought.lower() for kw in verification_keywords)

        if not has_evidence:
            logger.warning(f"Step {step_num}: Agent wants to terminate but thought "
                          f"doesn't show verification. Blocking termination.")
            # Override: force another observation
            code = "WAIT"  # or implement verification round

    return action, code
```

#### 3. **Implement Reflection Enforcement**

After each action, require agent to analyze the outcome in the next turn:

```python
def build_prompt(self, instruction, history, current_screenshot):
    # ... build base prompt ...

    if len(history) > 0:
        last_action = history[-1]["action"]
        # Add reflection prompt
        prompt += f"""

Previous action: {last_action}

BEFORE proceeding, you MUST:
1. Analyze the current screenshot
2. Determine if the previous action succeeded (look for visual changes)
3. Only proceed if you can SEE evidence the action worked
"""
    return prompt
```

#### 4. **Minimum Steps + Verification Checklist**

Prevent early termination and require checklist:

```python
MIN_STEPS = 3

def parse_termination(self, response, step_num, instruction):
    if step_num < MIN_STEPS:
        logger.info(f"Blocking termination at step {step_num} (min {MIN_STEPS})")
        return "WAIT"

    # Extract thought section
    thought = extract_section(response, "## Thought:")

    # Create task checklist (you could use LLM to generate this from instruction)
    checklist_prompt = f"""
Original task: {instruction}

You claim the task is complete. Create a checklist of requirements and verify each:

Checklist:
1. [Requirement 1]: VERIFIED/NOT VISIBLE
2. [Requirement 2]: VERIFIED/NOT VISIBLE
...

All verified? YES/NO
"""

    # Call LLM for verification
    verification = call_llm(checklist_prompt, current_screenshot)

    if "YES" in verification:
        return "DONE"
    else:
        logger.warning("Verification failed, continuing episode")
        return "WAIT"
```

#### 5. **Add Post-Action Confirmation Steps**

Modify your agent loop to add confirmation rounds:

```python
while not done and step < max_steps:
    response, action = agent.predict(instruction, obs)

    # Execute action
    obs, reward, done, info = env.step(action)

    # If action was impactful, add confirmation step
    if action in ["click", "type", "press enter"]:
        # Force agent to observe result before next action
        confirm_prompt = f"""
Previous action: {action}

Analyze the NEW screenshot and confirm:
1. What changed after the action?
2. Did the action succeed? (provide visual evidence)
3. What should happen next?

Format:
## Observation:
{analysis}

## Confirmation:
Action succeeded: YES/NO
Evidence: {what you see}
"""

        confirmation = agent.predict(confirm_prompt, obs)
        # Log this for debugging
```

#### 6. **Complete Working Example for Your Agent**

```python
# Your improved agent implementation

class ImprovedVisionAgent:
    def __init__(self):
        self.system_prompt = """
You are a GUI agent. You are given a task, a screenshot of the screen and your
previous interactions with the computer. You need to perform a series of actions
to complete the task.

CRITICAL RULES:
1. You need to **wait** explicitly for installation, website loading or commands to finish.
2. Don't terminate the task unless you are SURE the task is finished.
3. If you find that you can't finish the task, or the task is not finished EXACTLY
   as the instruction indicates (you have made progress but not finished the task
   completely), or the task is impossible to complete, you must report **failure**.

For each step, provide your response in this format:

# Step: {step_number}
## Observation:
{detailed screenshot analysis}

## Thought:
- Reflection on previous action: {evidence of success/failure}
- Progress: {what's completed}
- Next action: {what to do and why}

## Action:
{one sentence}

## Code:
```python
{code}
```
"""
        self.history = []
        self.min_steps = 3

    def predict(self, instruction, obs, step_num):
        # Build prompt with history
        prompt = self.build_prompt(instruction, self.history, step_num)

        # Call LLM
        response = call_vision_llm(prompt, obs["screenshot"])

        # Parse response
        action, code = self.parse_response(response, step_num, instruction)

        # Save to history
        self.history.append({
            "step": step_num,
            "response": response,
            "action": action,
            "code": code
        })

        return response, code

    def parse_response(self, response, step_num, instruction):
        # Extract sections
        thought = self.extract_section(response, "## Thought:")
        action = self.extract_section(response, "## Action:")
        code = self.extract_code(response)

        # Check for premature termination
        if "terminate" in code.lower():
            if step_num < self.min_steps:
                logger.warning(f"Blocked early termination at step {step_num}")
                return action, "WAIT"

            # Check if thought shows verification
            if "success" in code.lower():
                verification_keywords = [
                    "verified", "confirmed", "can see", "shows that",
                    "all requirements", "task is complete"
                ]
                has_verification = any(kw in thought.lower()
                                      for kw in verification_keywords)

                if not has_verification:
                    logger.warning("No verification in thought, blocking termination")
                    return action, "WAIT"

        return action, code

# Usage
agent = ImprovedVisionAgent()

for step in range(max_steps):
    response, code = agent.predict(instruction, obs, step)

    if code == "DONE":
        break

    obs, reward, done, info = env.step(code)
```

---

## The Key Difference: OSWorld's Success

**OSWorld prevents premature termination through PROMPT ENGINEERING, not code**:

1. ✅ **Forces step-by-step reasoning** (Observation → Thought → Action)
2. ✅ **Requires reflection** on previous action outcomes
3. ✅ **Sets high bar for completion** ("EXACTLY as the instruction indicates")
4. ✅ **Distinguishes partial from complete** ("made progress but not finished completely")
5. ✅ **Emphasizes waiting** for results before proceeding

Your agent probably has:
- ❌ Simple prompt: "Do the task, output code, use DONE when finished"
- ❌ No structured thinking requirement
- ❌ No reflection on previous actions
- ❌ No emphasis on visual verification
- ❌ No warning about waiting for results

**Copy the OpenCUA prompt structure and your agent will stop hallucinating success.**

---

## Quick Fix Checklist

- [ ] Replace your system prompt with OpenCUA-style structured format
- [ ] Add "Don't terminate unless you are SURE" warning
- [ ] Add "EXACTLY as the instruction indicates" requirement
- [ ] Require ## Observation section (forces visual analysis)
- [ ] Require ## Thought section with previous action reflection
- [ ] Add explicit wait instructions
- [ ] Set minimum steps before allowing termination (e.g., 3)
- [ ] Parse thought section and verify termination reasoning
- [ ] Test with tasks where agent previously terminated early

---

## Summary: The Real Solution

**The problem**: Your agent terminates after 1-2 steps claiming success without visual verification.

**The solution**: OSWorld solves this with **structured prompting** that:
1. Forces observation of current state
2. Requires reflection on previous actions
3. Sets strict completion criteria
4. Warns against premature termination

**Action items**:
1. Copy the OpenCUA prompt structure from this document
2. Implement the parsing logic to validate thought sections
3. Add minimum step guard
4. Test and iterate

The architecture is less important than the prompt. OSWorld's Qwen3VL agent uses simple parsing, but their **OpenCUA prompts** prevent hallucinated success through forcing structured reasoning.

---

## File References

- **Qwen3VL Agent Implementation**: `mm_agents/qwen3vl_agent.py`
- **OpenCUA Better Prompts**: `mm_agents/opencua/prompts.py` ⭐ **USE THIS**
- **Episode Loop**: `lib_run_single.py` (function `run_single_example`)
- **Image Processing**: `mm_agents/utils/qwen_vl_utils.py` (`smart_resize`)

---

## Quick Start Template

```python
from your_agent import ImprovedVisionAgent

# Initialize agent with OpenCUA-style prompting
agent = ImprovedVisionAgent(
    model="your-vision-model",
    history_n=4,
    coordinate_type="relative",  # Use 0-999 grid
    api_backend="openai",  # or "dashscope"
    max_tokens=32768,
    temperature=0.0,
)

# Reset for new episode
agent.reset()

# Episode loop
obs = env.get_observation()  # {"screenshot": bytes}
done = False
step = 0
max_steps = 15

while not done and step < max_steps:
    # Get action from agent
    response, actions = agent.predict(instruction="Click Firefox icon", obs=obs)

    # Execute actions
    for action in actions:
        if action == "DONE":
            done = True
            break

        # Execute in your environment
        obs, reward, done, info = env.step(action)

    step += 1

# Evaluate
result = env.evaluate()
print(f"Task success: {result}")
```

---

## File References

- **Agent Implementation**: `mm_agents/qwen3vl_agent.py`
- **System Prompts**: `mm_agents/prompts.py` (generic prompts, not Qwen3VL-specific)
- **Better Prompts**: `mm_agents/opencua/prompts.py` (reference for improvements)
- **Episode Loop**: `lib_run_single.py` (function `run_single_example`)
- **Image Processing**: `mm_agents/utils/qwen_vl_utils.py` (`smart_resize`)

---

## Summary

**OSWorld's Qwen3VL agent is a clean, functional implementation with weak termination safeguards.**

To build a robust agent:
1. **Copy the core architecture** (state management, prompt construction, parsing)
2. **Improve termination logic** (verification steps, better prompts, status checking)
3. **Emphasize visual verification** in prompts and architecture
4. **Test incrementally** with simple tasks before complex ones

The architecture is sound, but **preventing hallucinated success requires explicit verification mechanisms** that OSWorld does not implement.
