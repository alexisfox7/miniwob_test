"""
Runs Qwen3VL agent on MiniWoB++ tasks.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import yaml
from dotenv import load_dotenv

load_dotenv() # load api key

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.agents.qwen3vl_agent import Qwen3VLAgent
from old.miniwob_wrapper import MiniWoBWrapper
from src.envs.react_website_wrapper import ReactWebsiteWrapper
from src.envs.miniwob_executor import parse_pyautogui_to_env
from src.eval.metrics import EpisodeMeter, compute_metrics


# Configure logging with better formatting
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Set library loggers to WARNING to reduce noise
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('dashscope').setLevel(logging.WARNING)


def load_config(config_path: str) -> Dict:
    """Load config from YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_tasks_from_envlist(envlist_path: str) -> List[str]:
    """
    Load task list from envlist.txt file.

    Args:
        envlist_path: Path to envlist.txt file

    Returns:
        List of task IDs (without miniwob/ prefix, as expected by MiniWoBWrapper)
    """
    tasks = []
    with open(envlist_path, 'r') as f:
        for line in f:
            task = line.strip()
            if task and not task.startswith('#'):  # Skip empty lines and comments
                # Remove miniwob/ prefix if present (envlist.txt has plain names)
                if task.startswith('miniwob/'):
                    task = task[8:]  # Remove 'miniwob/' prefix
                tasks.append(task)
    return tasks


def run_episode(task_id: str, cfg: Dict, episode_num: int = 0, env_type: str = "miniwob") -> Dict:
    """
    Run a single episode of a task.

    Args:
        task_id: The task identifier (MiniWoB task ID or path to YAML file)
        cfg: Configuration dictionary
        episode_num: Episode number for logging
        env_type: Type of environment ("miniwob" or "react")

    Returns:
        Dictionary with episode results
    """
    logger.info(f"Starting episode {episode_num + 1} for task: {task_id}")

    # init env based on type
    if env_type == "react":
        # Load React website task from YAML
        env = ReactWebsiteWrapper(task_path=task_id)
    else:
        # Use MiniWoB++ environment
        env = MiniWoBWrapper(
            task_id=task_id,
            seed=cfg.get("seed", 0) + episode_num,
            headless=cfg.get("headless", False),
            visual_indicators=cfg.get("visual_indicators", False)
        )

    # init agent based on agent_type
    agent_type = cfg.get("agent_type", "qwen3vl")

    if agent_type == "uitars":
        agent = UITARSAgent(
            model=cfg.get("model", "bytedance/ui-tars-1.5-7b"),
            coordinate_type=cfg.get("coordinate_type", "relative"),
            history_n=cfg.get("history_n", 4),
            max_tokens=cfg.get("max_tokens", 2000),
            top_p=cfg.get("top_p", 0.9),
            temperature=cfg.get("temperature", 0.0),
        )
        agent.reset(logger)
    else:  # default to qwen3vl
        agent = Qwen3VLAgent(
            model=cfg.get("model", "qwen/qwen3-vl-8b-instruct"),
            coordinate_type=cfg.get("coordinate_type", "relative"),
            history_n=cfg.get("history_n", 4),
            max_tokens=cfg.get("max_tokens", 4096),
            top_p=cfg.get("top_p", 0.9),
            temperature=cfg.get("temperature", 0.0),
            api_backend="openai",  # openrouter
            enable_structured_thoughts=cfg.get("enable_structured_thoughts", False),
            enable_explicit_reflection=cfg.get("enable_explicit_reflection", False),
            skip_historical_screenshots=cfg.get("skip_historical_screenshots", False),
            disable_history=cfg.get("disable_history", False),
        )
        agent.reset(logger)

    # init metrics
    meter = EpisodeMeter(
        task_id,
        log_dir=cfg.get("log_dir", "logs"),
        episode_num=episode_num
    )

    # reset env
    obs = env.reset()
    done = False
    step = 0
    max_steps = cfg.get("max_steps", 30)

    logger.info(f"Task instruction: {obs['instruction']}")

    # main loop
    while not done and step < max_steps:
        logger.info(f"Step {step + 1}/{max_steps}")
        logger.debug(f"{'='*50}")

        # get prediction
        screenshot = obs["screenshot"]
        instruction = obs["instruction"]
        # get screen dimensions (default 160x210)
        actual_width = obs.get("screen_width", 160)
        actual_height = obs.get("screen_height", 210)

        try:
            # pass screenshot with dimensions
            obs_dict = {
                "screenshot": screenshot,
                "screen_width": actual_width,
                "screen_height": actual_height
            }
            response, pyauto = agent.predict(instruction, obs_dict)
            logger.debug(f"Generated actions: {pyauto}")
            logger.debug(f"Screen dimensions: {actual_width}x{actual_height}")
        except Exception as e:
            logger.error(f"Error getting agent prediction: {e}", exc_info=True)
            break

        # parse actions
        env_actions = parse_pyautogui_to_env(
            pyauto,
            actual_width,
            actual_height
        )

        if not env_actions:
            logger.warning("No valid actions generated, ending episode")
            break

        # execute actions
        for action in env_actions:
            action_type = action.get("type", "unknown")
            logger.info(f"  Action: {action_type} {action}")

            obs = env.step(action)
            reward = obs.get('reward', 0.0)
            done = obs.get('done', False)
            logger.info(f"  Result: reward={reward:.2f}, done={done}")

            meter.log_step(step, action, obs)
            step += 1

            # check done
            if action.get("type") == "terminate" or obs["done"]:
                done = True
                success = "SUCCESS" if reward > 0 else "FAILURE"
                logger.info(f"Episode ended: {success} (reward={reward:.2f})")
                break

            # check max steps
            if step >= max_steps:
                logger.warning(f"Reached max steps ({max_steps}) without completion")
                done = True
                break

    # close env
    env.close()

    # finish metrics
    result = meter.finish()

    # Log episode summary
    status_icon = "✓" if result['success'] else "✗"
    logger.info(f"{status_icon} Episode completed: {result['steps']} steps, "
                f"reward={result['total_reward']:.2f}, "
                f"duration={result['duration_seconds']:.1f}s")

    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run Qwen3VL agent on MiniWoB++ tasks or React websites")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task ID to run (MiniWoB task ID or path to YAML file for --react mode)"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=1,
        help="Number of episodes to run per task"
    )
    parser.add_argument(
        "--envlist",
        type=str,
        default="envlist.txt",
        help="Path to envlist.txt file containing task names (default: envlist.txt)"
    )
    parser.add_argument(
        "--use-envlist",
        action="store_true",
        help="Load tasks from envlist.txt instead of config file"
    )
    parser.add_argument(
        "--react",
        action="store_true",
        help="Use React website mode (tasks are YAML files, not MiniWoB task IDs)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser in headless mode (overrides config)"
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run browser in headed mode (overrides config)"
    )
    args = parser.parse_args()

    # load config
    cfg = load_config(args.config)

    # Override headless setting if specified via command line
    if args.headless:
        cfg["headless"] = True
    elif args.headed:
        cfg["headless"] = False

    # Determine environment type
    env_type = "react" if args.react else "miniwob"
    logger.info(f"Environment type: {env_type}")

    # get tasks
    if args.task:
        # Single task specified via command line
        tasks = [args.task]
    elif args.use_envlist:
        # Load tasks from envlist.txt
        logger.info(f"Loading tasks from {args.envlist}")
        tasks = load_tasks_from_envlist(args.envlist)
        logger.info(f"Loaded {len(tasks)} tasks from envlist")
    elif args.react:
        # For React mode, look for YAML files in examples/tasks/ directory
        tasks_dir = Path("examples/tasks")
        if tasks_dir.exists():
            tasks = [str(p) for p in tasks_dir.glob("*.yaml") if p.name != "example_task.yaml"]
            logger.info(f"Found {len(tasks)} React task files in {tasks_dir}")
        else:
            logger.error(f"Tasks directory not found: {tasks_dir}")
            tasks = []
    else:
        # Load tasks from config file
        tasks = cfg.get("tasks", ["miniwob/click-button-v1"])

    # Setup evaluation directory and create initial report file
    evaluations_dir = os.path.join(cfg.get("log_dir", "logs"), "evaluations")
    os.makedirs(evaluations_dir, exist_ok=True)

    # Create timestamped filename at start
    eval_start_time = datetime.now()
    timestamp = eval_start_time.strftime('%Y%m%d_%H%M%S')
    summary_path = os.path.join(evaluations_dir, f"eval_{timestamp}.json")

    # Helper function to save evaluation report
    def save_evaluation_report(all_results, tasks, is_final=False):
        """Save or update the evaluation report with current results."""
        overall_metrics = compute_metrics(all_results) if all_results else {}

        # Build structured multi-task evaluation report
        tasks_summary = []
        for tid in tasks:
            task_results = [r for r in all_results if r.get("task_id") == tid]
            if task_results:
                task_metrics = compute_metrics(task_results)
                # Add miniwob/ prefix for the report if not present
                task_name = tid if tid.startswith('miniwob/') else f'miniwob/{tid}'
                task_summary = {
                    "task": task_name,
                    "episodes": [
                        {
                            "episode": i,
                            "return": r.get("total_reward", 0.0),
                            "length": r.get("steps", 0),
                            "success": r.get("success", False),
                        }
                        for i, r in enumerate(task_results)
                    ],
                    "total_episodes": task_metrics["num_episodes"],
                    "success_count": task_metrics["num_successes"],
                    "avg_return": task_metrics["avg_reward"],
                    "avg_length": task_metrics["avg_steps"],
                    "success_rate": task_metrics["success_rate"],
                }
                tasks_summary.append(task_summary)

        evaluation_report = {
            "timestamp": timestamp,
            "model": cfg.get("model", "unknown"),
            "episodes_per_task": args.num_episodes,
            "max_steps": cfg.get("max_steps", 30),
            "total_tasks": len(tasks),
            "completed_tasks": len(tasks_summary),
            "tasks": tasks_summary,
            "overall_metrics": overall_metrics,
            "status": "complete" if is_final else "in_progress",
        }

        with open(summary_path, "w") as f:
            json.dump(evaluation_report, f, indent=2)

        return evaluation_report

    # run episodes
    all_results = []
    completed_tasks = 0

    for task_id in tasks:
        logger.info(f"\n{'='*60}")
        logger.info(f"Task: {task_id} ({completed_tasks + 1}/{len(tasks)})")
        logger.info(f"{'='*60}")

        task_results = []
        for episode_num in range(args.num_episodes):
            try:
                result = run_episode(task_id, cfg, episode_num, env_type=env_type)
                task_results.append(result)
                all_results.append(result)
            except Exception as e:
                logger.error(f"Error in episode {episode_num + 1}: {e}", exc_info=True)

        # compute task metrics
        if task_results:
            metrics = compute_metrics(task_results)
            logger.info(f"\n📊 Task Summary: {task_id}")
            logger.info(f"  Episodes:     {metrics['num_episodes']}")
            logger.info(f"  Success rate: {metrics['success_rate']:.1%}")
            logger.info(f"  Avg steps:    {metrics['avg_steps']:.1f}")
            logger.info(f"  Avg reward:   {metrics['avg_reward']:.3f}")

            # Save incremental evaluation report after each task
            completed_tasks += 1
            save_evaluation_report(all_results, tasks, is_final=False)
            logger.info(f"💾 Progress saved: {completed_tasks}/{len(tasks)} tasks completed")

    # compute overall metrics and save final report
    if all_results:
        overall_metrics = compute_metrics(all_results)
        logger.info(f"\n{'='*60}")
        logger.info(f"📈 OVERALL RESULTS")
        logger.info(f"{'='*60}")
        logger.info(f"  Total episodes: {overall_metrics['num_episodes']}")
        logger.info(f"  Success rate:   {overall_metrics['success_rate']:.1%}")
        logger.info(f"  Avg steps:      {overall_metrics['avg_steps']:.1f}")
        logger.info(f"  Avg reward:     {overall_metrics['avg_reward']:.3f}")
        logger.info(f"{'='*60}\n")

        # Save final evaluation report (marked as complete)
        save_evaluation_report(all_results, tasks, is_final=True)
        logger.info(f"✅ Final evaluation report saved: {summary_path}")


if __name__ == "__main__":
    main()
