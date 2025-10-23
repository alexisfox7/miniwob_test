# Deep Coordinate Investigation

## The Mystery: Different Models, Different Coordinates

### Test Setup
- **Screen size**: 160x210 pixels
- **Coordinate system**: 0-999 range (relative coordinates)
- **Task**: click-link - Click on a hyperlink in text
- **Typical link location**: Y=80-100 pixels (middle-lower area of 210px screen)

---

## Model Coordinate Outputs

### Qwen3-VL-8B
```
Step 1: [887, 399] → (142, 84) pixels
Step 2: [884, 418] → (142, 88) pixels
Step 3: [543, 472] → (87, 99) pixels
Step 4: [543, 472] → (87, 99) pixels  [REPEATS - Temperature issue]
```

**Analysis**:
- ✅ Coordinates are in **correct range** for text links (y=84-99 pixels)
- ❌ **Problem**: Repeats same coordinates despite temperature=0.3
- **Accuracy**: Good spatial understanding, but stuck in loop

### GPT-4o-mini
```
Step 1: [300, 130] → (48, 27) pixels
Step 2: [300, 160] → (48, 34) pixels
Step 3: [290, 160] → (46, 34) pixels
Step 4: [300, 90] → (48, 19) pixels
Step 5: [310, 90] → (50, 19) pixels
```

**Analysis**:
- ✅ Coordinates **vary each step** (temperature working!)
- ❌ **Problem**: All coordinates are in **HEADER AREA** (y=19-34 pixels)
- ❌ **Critical**: Model is clicking **50-80 pixels TOO HIGH**
- **Accuracy**: Poor spatial understanding, thinks links are near top

---

## Coordinate Math Breakdown

### Expected Link Location
```
Screen: 160x210 pixels
Text area: typically y=80-100 pixels
In 0-999 coords:
  y=80:  (80/210) * 999 = 380 in 0-999 coords
  y=100: (100/210) * 999 = 476 in 0-999 coords
```

### Qwen's Output [543, 472]
```
x: 543 → (543/999) * 160 = 87 pixels  ✓ Reasonable
y: 472 → (472/999) * 210 = 99 pixels  ✓ Perfect! (text area)
```

### GPT-4o-mini's Output [300, 130]
```
x: 300 → (300/999) * 160 = 48 pixels  ✓ X is fine
y: 130 → (130/999) * 210 = 27 pixels  ❌ Way too high! (header)
```

**GPT-4o-mini is off by 50-70 pixels in Y direction!**

---

## Why The Difference?

### Hypothesis 1: Training Data Differences
- **Qwen3-VL**: Trained specifically for vision-language tasks, better spatial reasoning
- **GPT-4o-mini**: General purpose, may have less precise spatial understanding

### Hypothesis 2: Coordinate System Interpretation
Both models see: "Output coordinates in the range 0-999 for both x and y"

**Qwen interprets**: 0-999 maps to actual screen dimensions (160x210)
- Correctly uses higher Y values (400-500) for middle/lower screen

**GPT-4o-mini interprets**: May think 0-999 is a 1000x1000 pixel space
- Uses lower Y values (100-160) thinking it's clicking in middle
- But on 160x210 screen, these map to top area!

### Hypothesis 3: Visual Grounding
Looking at GPT-4o-mini's response:
> "Click on the second occurrence of the link 'Eget' at adjusted coordinates"
> Outputs: [300, 130]

The model **thinks** it's clicking on text, but outputs header coordinates.
This suggests:
- It can SEE the links in the image
- But its coordinate mapping is **CALIBRATED WRONG**
- Possibly trained on different resolution images

---

## Performance Comparison

| Model | Coord Variation | Coord Accuracy | Success Rate | Usability |
|-------|----------------|----------------|--------------|-----------|
| **Qwen3-VL-8B** | ❌ None | ✅ Good (±5px) | 0-20% | Poor - infinite loops |
| **GPT-4o-mini** | ✅ Varies | ❌ Poor (off by 50px) | 0% | Poor - wrong area |

---

## Root Causes Summary

### Qwen3-VL Issue: Temperature Doesn't Work
- **Symptom**: Outputs [543, 472] for 7+ steps
- **Cause**: Tool calling with Qwen ignores temperature parameter
- **Evidence**: Model SAYS "adjust coordinates" but outputs identical values
- **Fix needed**: Programmatic coordinate jittering OR different model

### GPT-4o-mini Issue: Wrong Spatial Calibration
- **Symptom**: Clicks 50-70 pixels too high
- **Cause**: Model's coordinate system doesn't match screen dimensions
- **Evidence**: Outputs y=100-160 thinking it's middle, but maps to top 25% of screen
- **Fix needed**: Recalibrate coordinate mapping OR use better vision model

---

## Recommendations

### Option 1: Use Qwen with Coordinate Jittering
```python
# Add random offset when previous action failed
if previous_action_failed:
    x_offset = random.randint(-20, 20)
    y_offset = random.randint(-20, 20)
    adjusted_coords = (x + x_offset, y + y_offset)
```
**Pros**: Qwen has good spatial accuracy
**Cons**: Hacky solution, may look unnatural

### Option 2: Try GPT-4o (Full Version)
**Pros**: Should have better spatial reasoning than mini
**Cons**: More expensive (~10x cost of mini)

### Option 3: Switch to Absolute Coordinates
Instead of 0-999, tell model to output pixel coordinates directly
```python
coordinate_type: "absolute"
prompt: "The screen's resolution is 160x210. Output coordinates in pixels."
```
**Pros**: More explicit, may help GPT-4o-mini
**Cons**: Resolution-specific, less generalizable

### Option 4: Add Coordinate Examples in Prompt
```
Example: To click center of screen (160x210), use:
  x: 500 (center horizontally)
  y: 500 (center vertically, ~105 pixels)
```
**Pros**: Simple prompt fix
**Cons**: May not be enough to fix calibration

---

## Conclusion

The coordinate difference is **NOT** just about variation - it's about **fundamentally different spatial understanding**:

1. **Qwen3-VL**: Knows WHERE to click but CAN'T vary coordinates
2. **GPT-4o-mini**: CAN vary coordinates but doesn't know WHERE to click

Both have critical flaws that make them unsuitable for precise clicking tasks without fixes.

**Best path forward**: Test GPT-4o (full) or implement coordinate jittering for Qwen.
