# MiniWoB++ Agent with Qwen3VL

A closed-loop agent system that uses vision-language models (Qwen3VL) to interact with MiniWoB++ web automation tasks via the native MiniWoB++ library.

## Project Structure

```
.
├── agents/
│   ├── qwen3vl_agent.py          # Qwen3VL agent implementation
│   └── utils/                    # Agent utilities
│       ├── image_processing.py   # Image preprocessing for VLMs
│       ├── coordinate_utils.py   # Coordinate space conversion
│       └── response_parser.py    # LLM response parsing
├── envs/
│   ├── native_miniwob_wrapper.py # Native MiniWoB++ wrapper (coordinate-based)
│   └── miniwob_executor.py       # PyAutoGUI to MiniWoB++ action mapper
├── run/
│   └── agent_loop.py             # Main execution loop
├── configs/
│   └── config.yaml               # Configuration file
├── eval/
│   └── metrics.py                # Metrics tracking and logging
└── logs/                         # Episode logs and traces
```

## Architecture

This project uses the **native MiniWoB++ library** which supports direct coordinate-based actions (CLICK_COORDS). The agent:

1. **Environment** (`envs/native_miniwob_wrapper.py`): Takes screenshots of the browser
2. **Image Processing** (`agents/utils/image_processing.py`): Preprocesses screenshots for VLM
3. **Agent** (`agents/qwen3vl_agent.py`): Sends to vision-language model via OpenRouter API
4. **Response Parser** (`agents/utils/response_parser.py`): Extracts actions from LLM response
5. **Coordinate Converter** (`agents/utils/coordinate_utils.py`): Converts 0-999 relative coords to pixels
6. **Executor** (`envs/miniwob_executor.py`): Converts PyAutoGUI to MiniWoB++ actions
7. **Environment**: Executes pixel-based CLICK_COORDS actions in browser

## Requirements

- Python 3.10+ (tested on 3.10 and 3.11)
- OpenRouter API key (for accessing vision-language models)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up API Key

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-or-v1-your-key-here
OPENAI_BASE_URL=https://openrouter.ai/api/v1
```

Get your API key from: https://openrouter.ai/keys

The script automatically loads these variables using python-dotenv.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up your `.env` file with OpenRouter API key

3. Run a task:
   ```bash
   python -m run.agent_loop --task click-button
   ```

## Usage

### Run a Single Task

```bash
python -m run.agent_loop --task click-button
```

### Run Multiple Episodes

```bash
python -m run.agent_loop --task click-button --num-episodes 5
```

### Run All Tasks from Config

```bash
python -m run.agent_loop --config configs/config.yaml
```

### Run in Headless Mode

Edit `configs/config.yaml` and set:
```yaml
headless: true
```

## Configuration

Edit `configs/config.yaml` to customize:

- `model`: OpenRouter model (default: "qwen/qwen3-vl-8b-instruct")
  - Fast/cheap: "qwen/qwen3-vl-8b-instruct"
  - Better: "qwen/qwen-2-vl-72b-instruct"
  - Best: "anthropic/claude-3-5-sonnet"
- `coordinate_type`: "relative" (0-999) or "absolute" (pixels)
- `history_n`: Number of previous steps in context (default: 4)
- `max_steps`: Maximum steps per episode (default: 30)
- `tasks`: List of MiniWoB++ tasks to run
- `headless`: Whether to show browser (default: false)

## MiniWoB++ Tasks

### Easy Tasks (Good for Testing)
- `click-button` - Click a specific button
- `click-checkboxes` - Select checkboxes matching criteria
- `click-link` - Click a specific link
- `click-dialog` - Click button in a dialog box
- `click-tab` - Click to switch between tabs

### Medium Difficulty
- `click-widget` - Click specific UI widget
- `click-option` - Select from dropdown
- `focus-text` - Focus on specific text input
- `navigate-tree` - Navigate hierarchical tree structure

### Hard Tasks
- `ascending-numbers` - Click numbers in ascending order (requires precise coordinates)
- `book-flight` - Multi-step form filling
- `email-inbox` - Email management tasks

See `configs/config.yaml` for currently configured tasks.

## Output

The system generates:

1. **Console logs**: Real-time execution information with:
   - Agent responses and actions
   - Coordinate conversions
   - Green click indicators (visual feedback in browser)
   - Reward and done status after each action

2. **Episode logs**: JSON files in `logs/` directory with:
   - Step-by-step actions
   - Rewards and observations
   - Success/failure status
   - Timestamps

3. **Summary files**: Aggregate metrics across episodes

## Example Output

```
Starting episode 0 for task: click-button
Task instruction: Click on the button.

--- Step 1/30 ---
Screen resolution: 160x210
Processed image resolution: 160x210
Agent response: Action: Click the button.
<tool_call>
{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [499, 347]}}
</tool_call>

PyAutoGUI actions: ['pyautogui.click(79, 72)']
Using screen dimensions: 160x210
Click at coords: (79, 72)
Executing action: {'type': 'click', 'x': 79, 'y': 72}
After action reward: 1.0, done: True

Episode completed:
  Task: click-button
  Success: True
  Steps: 1
  Total Reward: 1.0
  Duration: 3.21s
```

## Visual Click Indicators

The wrapper injects lime green circles at exact click coordinates to help debug accuracy. These indicators:
- Appear at the precise pixel where the click occurs
- Fade out after 1 second
- Don't interfere with clicks (pointer-events: none)

This is separate from the purple Selenium indicators (which have a known visual offset but don't affect actual click positions).

## Troubleshooting

### Import Error: mm_agents.utils.qwen_vl_utils

You need the mm_agents package for the `smart_resize` utility. Install or provide this package.

### MiniWoB++ Installation Issues

Make sure you have:
```bash
pip install miniwob>=0.1.0
```

The native wrapper clones MiniWoB++ HTML files locally.

### API Rate Limits

The agent includes automatic retry logic with backoff. You can:
- Adjust `max_tokens` in config
- Use a faster/cheaper model
- Add delays between episodes

### Tasks Failing Due to Coordinate Accuracy

Small targets (like 11-pixel-wide numbers in ascending-numbers) are challenging for vision models. The 8B model may have 6-26 pixel errors. Solutions:
- Use larger models (72B or Claude)
- Test with easier tasks first (click-button, click-link)
- Verify clicks work correctly (check green indicators)

### Headless Mode Not Working

If you see browser windows when `headless: true`:
- Check that your config file is being loaded
- Verify the native MiniWoB++ library supports headless mode
- Try setting `render_mode=None` directly in the wrapper

## Removed Components

This is a simplified version. The following have been removed:
- **BrowserGym wrapper** - Used bid-based element selection (doesn't work for SVG/small elements)
- **DashScope API** - Now using OpenRouter exclusively
- **Debug scripts** - Cleaned up test files after coordinate system verification

## Code Organization

### Agent Utilities (`agents/utils/`)

The agent utilities provide reusable, well-tested components:

**`image_processing.py`**
- `process_image(image_bytes)`: Preprocesses screenshots for vision models
- `encode_image(image_content)`: Base64 encoding helper
- Handles smart resizing for large images while preserving MiniWoB screenshots

**`coordinate_utils.py`**
- `CoordinateConverter`: Converts between coordinate spaces
- Supports both relative (0-999) and absolute (pixel) coordinate systems
- Handles scaling from processed image dimensions to actual screen dimensions

**`response_parser.py`**
- `ResponseParser`: Extracts and converts LLM responses to executable actions
- Parses tool call JSON from model output
- Generates PyAutoGUI-compatible action code
- Integrates with coordinate converter for accurate positioning

## Technical Notes

### Coordinate System
- Vision model outputs coordinates in 0-999 relative space (when `coordinate_type: "relative"`)
- `CoordinateConverter` transforms to pixel space: `x_pixel = int((x / 999.0) * screen_width)`
- MiniWoB++ accepts pixel coordinates via CLICK_COORDS action (type=2)
- Rounding errors are <1 pixel (negligible)

### Known Issues
- Purple Selenium click indicators have visual offset (cosmetic only, actual clicks are correct)
- Small targets (<15px) may be missed by smaller models (use 72B+ for better accuracy)
- Some SVG elements don't have bid attributes (requires coordinate-based clicking)
