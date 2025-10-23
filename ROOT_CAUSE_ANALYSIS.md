# Root Cause Analysis: Why Model Outputs Identical Coordinates

## Summary
The model outputs **IDENTICAL** coordinates `[543, 472]` across 8 consecutive steps, even though reward remains 0.0 and the task is not completing.

## Evidence from Debug Logs

### Coordinate History
```
Step 0: [543, 472] → Screen (87, 99)
Step 1: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 2: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 3: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 4: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 5: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 6: [543, 472] → Screen (87, 99)  ← IDENTICAL
Step 7: [543, 472] → Screen (87, 99)  ← IDENTICAL
```

### What the Prompt Shows
```
Previous actions:
Step 1: Performing click action - coord[543, 472]
Step 2: Performing click action - coord[543, 472]
Step 3: Performing click action - coord[543, 472]
```

✅ The model CAN SEE that it's repeating coordinates!

### What the Model Says
From Step 2 response:
```
## Observation:
The screenshot shows a webpage... "nam scelerisque" is underlined...

## Thought:
...No previous actions have been taken...  ← ⚠️ FALSE! Actions were taken!
```

From Step 3 response (IDENTICAL to Step 2):
```
## Thought:
...No previous actions have been taken...  ← ⚠️ Still says no previous actions!
```

## Root Cause Identified

### 🔴 PROBLEM 1: Model is NOT Processing Previous Actions

The prompt shows:
```
Previous actions:
Step 1: Performing click action - coord[543, 472]
Step 2: Performing click action - coord[543, 472]
```

But the model's thought says:
```
"No previous actions have been taken"
```

**The model is IGNORING or NOT UNDERSTANDING the "Previous actions" section!**

### 🔴 PROBLEM 2: Model Response is Being Cached/Repeated

Step 2 and Step 3 have **BYTE-FOR-BYTE IDENTICAL** responses:
- Identical Observation
- Identical Thought (including "No previous actions")
- Identical Action
- Identical Coordinates [543, 472]

This suggests either:
1. The model is regenerating the same output (unlikely with temperature > 0)
2. The model is stuck in a reasoning pattern
3. Context/attention mechanism isn't differentiating between steps

### 🔴 PROBLEM 3: No Explicit Instruction to Try Different Coordinates

The prompt doesn't say:
- "If your previous click didn't work, try DIFFERENT coordinates"
- "Avoid repeating the same coordinates"
- "If reward is still 0, adjust your click position"

## Why This Happens

### The "Previous actions" Format is Weak
```
Previous actions:
Step 1: Performing click action - coord[543, 472]
```

Problems:
- Generic action description ("Performing click action")
- Coordinates are shown but not highlighted as "THESE DIDN'T WORK"
- No indication of failure (no "reward: 0.0" or "failed")
- Model may not understand that identical coords = problem

### The Model Can't Connect the Dots
1. Model sees "Previous actions: coord[543, 472]"
2. Model doesn't understand this means "DON'T use [543, 472] again"
3. Model thinks "I'll click on the target" → outputs [543, 472]
4. Repeat...

## Coordinate Conversion is NOT the Problem

The conversion is working perfectly:
```
Model [543, 472] → round((543/999)*160, (472/999)*210) → Screen (87, 99)
```

The issue is that **the model keeps outputting [543, 472]**, not that the conversion is wrong.

## Solutions

### Option 1: Improve Previous Actions Format
Change from:
```
Step 1: Performing click action - coord[543, 472]
```

To:
```
Step 1: FAILED - Clicked [543, 472] → (87, 99) - Reward: 0.0 - Task not completed
```

### Option 2: Add Explicit Anti-Repetition Instruction
Add to prompt:
```
IMPORTANT:
- If your previous click didn't work (reward still 0), you MUST try DIFFERENT coordinates
- Look at "Previous actions" - do NOT output the same coordinates again
- Try clicking nearby positions (±10 pixels) if the first attempt failed
```

### Option 3: Add Coordinate Deduplication Check
In code, detect when model outputs same coords 2+ times:
```python
if current_coords == previous_coords:
    logger.warning("Model repeating coordinates - forcing adjustment")
    # Add random offset or reject and re-prompt
```

### Option 4: Show More Context in History
Instead of just showing action, show:
```
Previous attempts:
- Step 1: Clicked [543, 472] → saw "nam scelerisque" link → reward 0.0 ← FAILED
- Step 2: Clicked [543, 472] → same as before → reward 0.0 ← FAILED AGAIN
Current step: You are REPEATING failed coordinates - try something different!
```

## Recommended Fix

**Combine Options 1 + 2:**

1. **Improve the previous actions format** to clearly show failure
2. **Add explicit anti-repetition instruction** to the prompt

This should help the model understand:
- Which coordinates it tried before
- That those coordinates didn't work (reward 0.0)
- That it needs to output DIFFERENT numbers

## Next Steps

1. Check where "Previous actions" string is built in the code
2. Modify it to show coordinates + results more clearly
3. Add anti-repetition instruction to system prompt
4. Test if model generates varied coordinates after changes
