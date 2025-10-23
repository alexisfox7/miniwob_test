# MiniWoB++ Evaluation Guide

## Quick Start

Activate the correct virtual environment and evaluate:

```bash
source .venv/bin/activate  # IMPORTANT: use .venv, not venv!
python evaluate_all_tasks.py --num-episodes 5
```

**Note**: The browser will be visible by default. To run headless, set `headless: true` in `configs/config.yaml`.

## Usage Examples

### Evaluate all tasks (130 tasks, 5 episodes each)
```bash
python evaluate_all_tasks.py --num-episodes 5
```

### Evaluate specific tasks
```bash
python evaluate_all_tasks.py --tasks click-button choose-date login-user --num-episodes 10
```

### Evaluate all "click" tasks
```bash
python evaluate_all_tasks.py --filter click --num-episodes 5
```

### Quick test on first 10 tasks
```bash
python evaluate_all_tasks.py --limit 10 --num-episodes 3
```

### Use custom configuration
```bash
python evaluate_all_tasks.py --config configs/my_config.yaml --num-episodes 5
```

### Save results to specific directory
```bash
python evaluate_all_tasks.py --output-dir my_results --num-episodes 5
```

## Command-Line Options

- `--config PATH`: Path to YAML configuration file (default: `configs/config.yaml`)
- `--tasks TASK1 TASK2 ...`: Specific tasks to evaluate (default: all tasks)
- `--num-episodes N`: Number of episodes per task (default: 5)
- `--output-dir DIR`: Directory to save results (default: `eval_results`)
- `--filter STRING`: Only run tasks containing this string (e.g., `--filter click`)
- `--limit N`: Limit to first N tasks (useful for quick testing)

## Output Files

The evaluation creates two files in the output directory:

1. **`evaluation_TIMESTAMP.json`**: Detailed results including:
   - Overall metrics (success rate, avg reward, avg steps)
   - Per-task summaries
   - Individual episode results
   - Configuration used

2. **`summary_TIMESTAMP.csv`**: CSV summary with columns:
   - task: Task ID
   - success_rate: Success rate (0-1)
   - avg_reward: Average reward
   - avg_steps: Average number of steps
   - num_episodes: Number of episodes

## Output Format

### Console Output

```
================================================================================
EVALUATING 3 TASKS WITH 2 EPISODES EACH
================================================================================

[1/3] Task: click-button
--------------------------------------------------------------------------------
  Episode 1/2: ✓ SUCCESS (reward=1.00, steps=1)
  Episode 2/2: ✓ SUCCESS (reward=1.00, steps=1)

  Task Summary: 100.0% success, avg reward=1.000, avg steps=1.0

[2/3] Task: click-button-sequence
...

================================================================================
OVERALL RESULTS
================================================================================
Total Episodes: 6
Success Rate: 100.0%
Average Reward: 1.000
Average Steps: 2.2

================================================================================
TASK BREAKDOWN (sorted by success rate)
================================================================================
Task                                     Success Rate   Avg Reward  Avg Steps
--------------------------------------------------------------------------------
click-button                                  100.0%        1.000        1.0
click-button-sequence                         100.0%        1.000        2.0
click-checkboxes                              100.0%        1.000        3.5
```

## Example: Running Full Evaluation

To run a comprehensive evaluation on all 130 tasks:

```bash
# Activate virtual environment
source .venv/bin/activate

# Run evaluation with 5 episodes per task
python evaluate_all_tasks.py --num-episodes 5 --output-dir full_eval

# This will take a while (130 tasks × 5 episodes = 650 episodes)
# Results will be saved to full_eval/
```

## Analyzing Results

### View CSV in terminal
```bash
cat eval_results/summary_*.csv | column -t -s,
```

### View top performing tasks
```bash
cat eval_results/summary_*.csv | sort -t, -k2 -rn | head -20
```

### View struggling tasks
```bash
cat eval_results/summary_*.csv | sort -t, -k2 -n | head -20
```

### Count successful tasks
```bash
awk -F, '$2 > 0.5' eval_results/summary_*.csv | wc -l
```

## Tips

1. **Start small**: Test with `--limit 5` or `--filter click` before running all tasks
2. **Monitor progress**: The script shows real-time progress and results
3. **Adjust episodes**: Use fewer episodes (`--num-episodes 1`) for quick tests
4. **Focus on task types**: Use `--filter` to evaluate specific task categories
5. **Check logs**: Individual episode logs are saved in `logs/` directory

## Available Task Categories

Some common task filters:

- `--filter click`: Click-based tasks (buttons, checkboxes, etc.)
- `--filter choose`: Choice/selection tasks
- `--filter login`: Login form tasks
- `--filter search`: Search-related tasks
- `--filter email`: Email-related tasks
- `--filter social`: Social media tasks

## Troubleshooting

If evaluation fails:

1. Check that MiniWoB++ is properly installed
2. Verify MINIWOB_URL is set correctly in .env
3. Check API credentials (OPENAI_API_KEY or DASHSCOPE_API_KEY)
4. Review logs in `logs/` directory for specific errors
5. Try running a single task first: `python -m run.agent_loop --task click-button`
