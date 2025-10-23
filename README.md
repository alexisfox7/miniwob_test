# MiniWoB++ Agent with Qwen3VL

This project implements a closed-loop agent system that uses Qwen3VL vision-language model to interact with MiniWoB++ web automation tasks.

## Project Structure

```
.
├── agents/
│   └── qwen3vl_agent.py          # Qwen3VL agent implementation
├── envs/
│   ├── miniwob_wrapper.py        # MiniWoB++ environment wrapper
│   └── miniwob_executor.py       # PyAutoGUI to MiniWoB++ action mapper
├── run/
│   └── agent_loop.py             # Main execution loop
├── configs/
│   └── config.yaml               # Configuration file
├── eval/
│   └── metrics.py                # Metrics tracking and logging
├── logs/                         # Episode logs and traces
└── plan.md                       # Implementation plan
```

## Requirements

- **Python 3.10 or 3.11** (REQUIRED)
  - ✅ Python 3.10.x - Recommended
  - ✅ Python 3.11.x - Recommended
  - ❌ Python 3.9 - Too old (browsergym-miniwob requires 3.10+)
  - ❌ Python 3.13+ - Too new (greenlet dependency won't compile)
- For Python 3.9, use the original `miniwob` package instead (see requirements.txt)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This includes all required packages including `browsergym-miniwob` (the recommended MiniWoB++ environment).

**Note:** If using Python 3.9, edit `requirements.txt` to use `miniwob` instead of `browsergym-miniwob`.

### 2. Set up API Keys

Create or edit the `.env` file in the project root with your API credentials:

**For OpenRouter** (Recommended):
```bash
OPENAI_API_KEY=sk-or-v1-your-key-here
OPENAI_BASE_URL=https://openrouter.ai/api/v1
```

Get your API key from: https://openrouter.ai/keys

**For DashScope** (Alibaba Cloud):
```bash
DASHSCOPE_API_KEY=your-api-key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1
```

**For OpenAI**:
```bash
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
```

The script automatically loads these variables using python-dotenv - no need to manually export them!

## Quick Start with OpenRouter

1. Get your OpenRouter API key from https://openrouter.ai/keys

2. The `.env` file is already created with your API key. The script will automatically load it using python-dotenv.

3. Install all dependencies (includes browsergym-miniwob):
   ```bash
   pip install -r requirements.txt
   ```

4. Run a task:
   ```bash
   python -m run.agent_loop --task click-button-v1
   ```

**Note:** Environment variables are automatically loaded from `.env` file. No need to manually export them!

## Usage

### Run a Single Task

```bash
python -m run.agent_loop --task click-button-v1
```

### Run Multiple Episodes

```bash
python -m run.agent_loop --task click-button-v1 --num-episodes 5
```

### Run All Tasks from Config

```bash
python -m run.agent_loop --config configs/config.yaml
```

### Custom Configuration

Edit `configs/config.yaml` to customize:
- Model settings (api_backend, model name)
- Agent parameters (history_n, coordinate_type)
- Tasks to run
- Screen resolution
- Maximum steps per episode

## Configuration Options

Key configuration parameters in `config.yaml`:

- `api_backend`: "dashscope" or "openai" (use "openai" for OpenRouter)
- `model`: Model name
  - For OpenRouter: "qwen/qwen3-vl-8b-instruct" (default), "qwen/qwen-2-vl-72b-instruct", "anthropic/claude-3-5-sonnet", etc.
  - For DashScope: "qwen3-vl"
  - For OpenAI: "gpt-4-vision-preview"
- `coordinate_type`: "relative" (0-999 grid) or "absolute" (pixel coordinates)
- `history_n`: Number of previous steps to include in context
- `enable_thinking`: Enable extended reasoning mode (DashScope only)
- `max_steps`: Maximum steps per episode
- `render_size`: Screenshot dimensions [width, height]
- `max_tokens`: Maximum tokens for response (adjust based on model limits)

## Output

The system generates:

1. **Console logs**: Real-time execution information
2. **Episode logs**: Detailed JSON files in `logs/` directory with:
   - Step-by-step actions
   - Rewards and observations
   - Success/failure status
3. **Summary files**: Aggregate metrics across episodes

## Example Output

```
Starting episode 0 for task: click-button-v1
Task instruction: Click on the button labeled "Submit"

--- Step 1/30 ---
Agent response: Action: Click the submit button
PyAutoGUI actions: ['pyautogui.click(512, 384)']
Executing action: {'type': 'click', 'x': 512, 'y': 384}

Episode completed:
  Task: click-button-v1
  Success: True
  Steps: 1
  Total Reward: 1.0
  Duration: 2.34s
```

## Milestone 1 Acceptance Tests

- [x] Runnable `python -m run.agent_loop --task click-button-v1`
- [x] Produces JSON summary with success status
- [x] Saves per-step logs and screenshots
- [x] Handles relative vs absolute coordinates
- [x] Handles wait/terminate tokens

## Troubleshooting

### Import Error: mm_agents.utils.qwen_vl_utils

You need to install or provide the mm_agents package. This contains the `smart_resize` utility for image processing.

### Environment Not Found

Make sure you've installed either `browsergym-miniwob` or `miniwob`. The wrapper will try both.

### API Rate Limits

The agent includes automatic retry logic with backoff. Adjust `max_tokens` and `thinking_budget` if needed.

## Next Steps

After Milestone 1, potential enhancements:
- Add more sophisticated action mapping
- Implement better error recovery
- Add screenshot saving to logs
- Support more MiniWoB++ tasks
- Implement multi-task evaluation
