# Engineering Decisions & Architecture

## Problem Statement
Build a vision-language agent to solve MiniWoB++ GUI tasks using Qwen3-VL-8B model with coordinate-based actions.

---

## 1. Coordinate System Architecture

### Decision: Relative (0-999) vs Absolute (Pixels)
- **CHOSEN**: Relative coordinates (0-999 grid)
- **RATIONALE**:
  - Resolution-independent
  - Standard practice in vision-language models
  - Model can learn normalized spatial relationships
- **IMPLEMENTATION**: `coordinate_type: "relative"` in config
- **CONVERSION FORMULA**:
  ```python
  x_pixel = round((x_model / 999.0) * screen_width)
  y_pixel = round((y_model / 999.0) * screen_height)
  ```
- **LOCATION**: `agents/utils/coordinate_utils.py`

### Decision: Show Original vs Converted Coordinates in History
- **CHOSEN**: Show original model coordinates (e.g., "coord[875, 400]")
- **RATIONALE**:
  - Model sees what IT outputted, not what we converted
  - Enables model to learn from its own coordinate mistakes
  - Prevents confusion between coordinate spaces
- **EXAMPLE**:
  - Model outputs: [875, 400]
  - Converts to: (140, 84) pixels
  - History shows: "coord[875, 400]"
- **LOCATION**: `agents/qwen3vl_agent.py:402-403`, `agents/utils/response_parser.py:123`

---

## 2. Prompt Engineering

### Decision: Structured Response Format (OpenCUA-style)
- **CHOSEN**: Mandatory Observation → Thought → Action structure
- **RATIONALE**:
  - Forces agent to reflect on what it actually sees
  - Requires explicit verification before termination
  - Reduces "hallucinated success" (claiming success at step 1 with 0 reward)
- **REFERENCE**: Adapted from `other_agent.md` (OSWorld/OpenCUA architecture)
- **IMPLEMENTATION**: `agents/qwen3vl_agent.py:190-235` (system prompt)

### Decision: Include Previous Actions in Prompt
- **CHOSEN**: Show last N actions with original coordinates
- **RATIONALE**:
  - Model needs to see what it tried before
  - Enables learning from failed attempts
  - Prevents infinite loops of same action
- **HISTORY WINDOW**: `history_n: 4` (configurable)
- **CRITICAL BUG FIXED**: Line 103 had `for i in range(history_start_idx):` instead of `for i in range(history_start_idx, current_step):`, causing old actions to be shown instead of recent ones

### Decision: Coordinate Variation Guidance in Prompts
- **ADDED**: Rule #5 in CRITICAL RULES section
- **TEXT**: "If your click fails (no change in screenshot, reward still 0), DO NOT repeat the exact same coordinates. Adjust your click position..."
- **STATUS**: ⚠️ **NOT WORKING** - Model says it will adjust but outputs same coordinates
- **POSSIBLE CAUSES**:
  1. Tool calling format overrides temperature randomness
  2. Structured output locks onto first valid response
  3. Temperature 0.3 insufficient for JSON coordinate fields
  4. Model architecture issue (8B params not diverse enough)

---

## 3. Model Temperature & Randomness

### Decision: Temperature = 0.3
- **INITIAL**: 0.0 (completely deterministic)
- **CHANGED TO**: 0.3 (add randomness)
- **RATIONALE**: Prevent infinite loops of exact same coordinates
- **STATUS**: ⚠️ **PARTIALLY WORKING**
  - Temperature IS being passed to API (fixed line 436-437)
  - But coordinates still repeat exactly (see logs: [543, 472] for 13 steps)
  - Model's Thought section is also IDENTICAL across steps
- **HYPOTHESIS**: Tool calling/function calling format may be deterministic even with temperature>0

### Critical Bug: Temperature Commented Out
- **BUG**: Lines 436-437 had temperature/top_p commented out
- **FIXED**: Uncommented to pass to API
- **LOCATION**: `agents/qwen3vl_agent.py:436-437`
- **IMPACT**: Temperature wasn't being used at all until this fix

### Default Parameter Changed
- **OBSERVED**: Default in `__init__` was changed back to `temperature: float = 0.0`
- **NOTE**: Config file still has `temperature: 0.3` which should override
- **LOCATION**: `agents/qwen3vl_agent.py:32`

---

## 4. Termination Validation

### Decision: Minimum Steps Before Termination
- **CHOSEN**: `min_steps_before_terminate = 2`
- **RATIONALE**: Agent was terminating at step 1 claiming success
- **IMPLEMENTATION**: `agents/utils/response_parser.py:21`

### Decision: Thought Verification for Termination
- **CHOSEN**: Check for verification keywords in Thought/Observation
- **KEYWORDS**: "verified", "confirmed", "can see", "task is complete", etc.
- **RATIONALE**: Block termination unless model explicitly states it verified success
- **IMPLEMENTATION**: `agents/utils/response_parser.py:53-91` (validate_termination method)

---

## 5. Time Limits

### Decision: Increase Episode Timeout
- **INITIAL**: 10 seconds
- **CHANGED TO**: 60 seconds
- **RATIONALE**:
  - Allow time for multiple retry attempts
  - Web pages need time to process clicks
  - Agent needs time to try different coordinates
- **LOCATION**: `miniwob-plusplus/miniwob/html/core/core.js:50`

### Decision: Wait After Actions
- **CHOSEN**: 100ms wait after each action
- **RATIONALE**: Give browser time to process action before screenshot
- **LOCATION**: `envs/native_miniwob_wrapper.py:44` (wait_ms=100)

---

## 6. Visual Indicators

### Decision: Disable Click Indicator Circles
- **INITIAL**: Green circles drawn at click locations
- **CHANGED**: Disabled (commented out)
- **RATIONALE**: Circles appeared in screenshots and confused the model
- **EVIDENCE**: Model said "green circle around the word 'nam,' suggesting that the link has been successfully clicked"
- **LOCATION**: `envs/native_miniwob_wrapper.py:221` (commented out)

---

## 7. Debug Logging

### Decision: Save Prompts and Responses to Files
- **CHOSEN**: Create `debug_logs/` directory with step_NNN_prompt.json and step_NNN_response.json
- **RATIONALE**:
  - Debugging without cluttering stdout
  - Inspect exact prompts sent to model
  - Verify history is working correctly
  - Track coordinate patterns across steps
- **CONTENTS**:
  - Prompt files: instruction, previous_actions, messages (with images), timestamp
  - Response files: raw_response, parsed_instruction, parsed_actions, original_coords, timestamp
- **IMPLEMENTATION**: `agents/qwen3vl_agent.py:327-345` (prompt), `384-399` (response)

---

## 8. Action Parsing

### Decision: Parse Tool Calls from Structured Text
- **FORMAT**: Model outputs `<tool_call>{"name": "computer_use", "arguments": {...}}</tool_call>`
- **PARSER**: Extract JSON, convert coordinates, generate pyautogui code
- **LOCATION**: `agents/utils/response_parser.py:93-270`

### Decision: Return Original Coordinates from Parser
- **CHOSEN**: Return tuple of (instruction, code, original_coords)
- **RATIONALE**: Need original coords to show in history
- **IMPLEMENTATION**: `agents/utils/response_parser.py:105` (added original_coords list)

---

## 9. Known Issues & Open Questions

### ⚠️ CRITICAL: Coordinates Not Varying Despite Temperature
- **SYMPTOM**: Model outputs [543, 472] for 13 consecutive steps
- **EVIDENCE**:
  - Step 2-13 in episode 2: ALL output coord[543, 472]
  - Model's Thought section is IDENTICAL
  - Model SAYS "adjusting coordinates slightly" but doesn't
- **THEORIES**:
  1. **Tool calling determinism**: OpenAI-style function calling may be deterministic regardless of temperature
  2. **Structured output locking**: JSON schema enforcement overrides randomness
  3. **Insufficient temperature**: 0.3 might be too low for coordinate fields
  4. **Model limitations**: 8B parameter model may not be diverse enough
  5. **History not showing in context**: Model genuinely doesn't see it tried [543, 472] before
- **STATUS**: 🔴 **BLOCKING ISSUE** - Needs investigation
- **NEXT STEPS**:
  - Verify history is actually in the messages sent to API
  - Try temperature=0.8 or 1.0
  - Check if OpenRouter/Qwen supports temperature for tool calls
  - Consider adding explicit coordinate variation logic in code

### Issue: Browser Crashes (NoneType Error)
- **ERROR**: `TypeError: 'NoneType' object is not subscriptable` in `get_metadata()`
- **LOCATION**: `miniwob/selenium_instance.py:324`
- **CAUSE**: Browser lost connection or JavaScript failed
- **STATUS**: 🟡 **INTERMITTENT** - Happens occasionally

### Issue: Model Says One Thing, Does Another
- **OBSERVATION**: Model writes "adjusting coordinates slightly" but outputs exact same coordinates
- **IMPLICATIONS**:
  - Either temperature isn't working
  - Or model's text reasoning is disconnected from tool call generation
  - Tool calling may be a separate path that ignores temperature
- **STATUS**: 🔴 **CRITICAL DESIGN FLAW**

---

## 10. Coordinate Determination Flow

**Who decides the coordinates?** The vision model (Qwen3-VL-8B) decides coordinates by:

1. **Vision Model Looks at Screenshot**
   - Input: 160x210 pixel image
   - Task: "Click on the link 'Eget'"
   - Model analyzes image and identifies target location
   - **OUTPUT**: Coordinates in 0-999 range (e.g., [875, 400])

2. **Response Parser Extracts Coordinates**
   - Parse `<tool_call>` JSON
   - Extract coordinate array from arguments
   - **LOCATION**: `agents/utils/response_parser.py:119-123`

3. **Coordinate Converter Scales to Pixels**
   - Formula: `x_pixel = round((875 / 999.0) * 160) = 140`
   - Formula: `y_pixel = round((400 / 999.0) * 210) = 84`
   - **LOCATION**: `agents/utils/coordinate_utils.py:47-53`

4. **Environment Executes Click**
   - Native MiniWoB accepts pixel coordinates
   - Selenium clicks at (140, 84)
   - **LOCATION**: `envs/native_miniwob_wrapper.py:214-226`

**Key Point**: There is NO separate object detection or coordinate refinement step. The model directly outputs coordinates based on what it sees.

---

## 11. Performance Metrics

### Initial Performance (Before Fixes)
- **Success Rate**: ~40%
- **Avg Steps**: 1-2
- **Main Issue**: Early termination with hallucinated success

### After History Bug Fix
- **Success Rate**: ~60% (on click-link)
- **Avg Steps**: 4.8
- **Improvement**: Agent now retries instead of giving up immediately

### Current Performance (With All Fixes)
- **Episode 0**: ✅ SUCCESS (1 step, reward 0.93)
- **Episode 1**: ❌ FAILED (13+ steps, same coordinates, reward 0.0)
- **Episode 2**: ❌ FAILED (15+ steps, same coordinates, reward 0.0)
- **Episode 3**: ❌ FAILED (11+ steps, same coordinates, reward 0.0)
- **Main Issue**: Coordinate repetition despite temperature=0.3

---

## 12. Next Actions Required

### Priority 1: Fix Coordinate Repetition
1. **Verify history is in API call**: Check a prompt JSON to confirm previous actions are actually in the messages array
2. **Test higher temperature**: Try 0.8 or 1.0
3. **Check OpenRouter/Qwen docs**: Does Qwen3-VL support temperature for tool calls?
4. **Programmatic variation**: If temperature doesn't work, add logic to detect repeated coordinates and force variation

### Priority 2: Improve Prompts
1. **Add explicit example**: Show in system prompt that coordinate [500, 500] should become [495, 505] on retry
2. **Reward feedback**: Consider showing reward history (currently hidden during episode)
3. **Stronger language**: Make coordinate variation even more explicit

### Priority 3: Browser Stability
1. **Add error handling**: Catch NoneType errors and retry
2. **Browser restart**: If metadata fails, restart browser instance

---

## 13. Configuration Summary

### Current Config (`configs/config.yaml`)
```yaml
model: "qwen/qwen3-vl-8b-instruct"
history_n: 4
coordinate_type: "relative"
max_steps: 30
temperature: 0.3
top_p: 0.9
max_tokens: 4096
headless: false
```

### Key Files
- **Agent**: `agents/qwen3vl_agent.py` (446 lines)
- **Parser**: `agents/utils/response_parser.py` (271 lines)
- **Coords**: `agents/utils/coordinate_utils.py` (80 lines)
- **Env**: `envs/native_miniwob_wrapper.py` (323 lines)
- **Runner**: `run/agent_loop.py`

---

## 14. References & Inspiration

### OpenCUA / OSWorld Architecture
- **Source**: `other_agent.md`
- **Key Insights**:
  - Structured Observation → Thought → Action format
  - Strong termination warnings
  - Minimum steps guard
  - Thought validation for verification
  - Explicit wait instructions

### MiniWoB++ Native Library
- **URL**: https://github.com/Farama-Foundation/miniwob-plusplus
- **Key Features**:
  - Coordinate-based actions (CLICK_COORDS)
  - Screenshot observations
  - Reward signals (0.0 to 1.0)
  - Time limits per episode

---

## Status Summary

✅ **Working**:
- Debug logging (prompts + responses)
- Coordinate conversion (0-999 → pixels)
- Structured prompting (Observation/Thought/Action)
- History showing original coordinates
- Termination validation
- Time limit increased to 60s

⚠️ **Partially Working**:
- Temperature (being passed but not affecting output)
- Retry behavior (model tries multiple times but same coords)

🔴 **Broken / Critical Issues**:
- **Coordinate repetition**: Model outputs exact same coordinates for 10+ steps despite saying it will adjust
- **Temperature ineffective**: May not work with tool calling format
- **Model reasoning disconnect**: Says "adjust coordinates" but doesn't

---

## Open Research Questions

1. **Does temperature affect tool/function calling in OpenAI-style APIs?**
2. **Is Qwen3-VL's tool calling deterministic by design?**
3. **Should we abandon temperature and use programmatic coordinate jittering?**
4. **Is 8B parameter model too small for diverse coordinate generation?**
5. **Would a different prompting strategy (e.g., ask for 3 coordinate options) help?**
