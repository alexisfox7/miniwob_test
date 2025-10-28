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
from typing import Dict

import yaml
from dotenv import load_dotenv

load_dotenv() # load api key

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.qwen3vl_agent import Qwen3VLAgent
from agents.uitars_agent import UITARSAgent
from envs.miniwob_wrapper import MiniWoBWrapper
from envs.miniwob_executor import parse_pyautogui_to_env
from eval.metrics import EpisodeMeter, compute_metrics


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict:
    """Load config from YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def run_episode(task_id: str, cfg: Dict, episode_num: int = 0) -> Dict:
    """
    Run a single episode of a MiniWoB++ task.

    Args:
        task_id: The MiniWoB++ task identifier
        cfg: Configuration dictionary
        episode_num: Episode number for logging

    Returns:
        Dictionary with episode results
    """
    logger.info(f"Starting episode {episode_num} for task: {task_id}")

    # init env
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
    meter = EpisodeMeter(task_id, log_dir=cfg.get("log_dir", "logs"))

    # reset env
    obs = env.reset()
    done = False
    step = 0
    max_steps = cfg.get("max_steps", 30)

    logger.info(f"Task instruction: {obs['instruction']}")

    # main loop
    while not done and step < max_steps:
        logger.info(f"\n--- Step {step + 1}/{max_steps} ---")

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
            logger.info(f"PyAutoGUI actions: {pyauto}")
            logger.info(f"Using screen dimensions: {actual_width}x{actual_height}")
        except Exception as e:
            logger.error(f"Error getting agent prediction: {e}")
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
            logger.info(f"Executing action: {action}")

            obs = env.step(action)
            logger.info(f"After action reward: {obs.get('reward', 0.0)}, done: {obs.get('done', False)}")

            meter.log_step(step, action, obs)
            step += 1

            # check done
            if action.get("type") == "terminate" or obs["done"]:
                done = True
                logger.info(f"Episode ended. Done: {obs['done']}, Reward: {obs.get('reward', 0.0)}")
                break

            # check max steps
            if step >= max_steps:
                logger.info(f"Reached max steps ({max_steps})")
                done = True
                break

    # close env
    env.close()

    # finish metrics
    result = meter.finish()

    logger.info(f"\nEpisode completed:")
    logger.info(f"  Task: {task_id}")
    logger.info(f"  Success: {result['success']}")
    logger.info(f"  Steps: {result['steps']}")
    logger.info(f"  Total Reward: {result['total_reward']}")
    logger.info(f"  Duration: {result['duration_seconds']:.2f}s")

    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run Qwen3VL agent on MiniWoB++ tasks")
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
        help="Task ID to run (overrides config)"
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=1,
        help="Number of episodes to run per task"
    )
    args = parser.parse_args()

    # load config
    cfg = load_config(args.config)

    # get tasks
    if args.task:
        tasks = [args.task]
    else:
        tasks = cfg.get("tasks", ["click-button-v1"])

    # run episodes
    all_results = []
    for task_id in tasks:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running task: {task_id}")
        logger.info(f"{'='*60}\n")

        task_results = []
        for episode_num in range(args.num_episodes):
            try:
                result = run_episode(task_id, cfg, episode_num)
                task_results.append(result)
                all_results.append(result)
            except Exception as e:
                logger.error(f"Error running episode {episode_num} for task {task_id}: {e}")
                import traceback
                traceback.print_exc()

        # compute task metrics
        if task_results:
            metrics = compute_metrics(task_results)
            logger.info(f"\nTask {task_id} metrics:")
            logger.info(f"  Episodes: {metrics['num_episodes']}")
            logger.info(f"  Success rate: {metrics['success_rate']:.2%}")
            logger.info(f"  Avg steps: {metrics['avg_steps']:.1f}")
            logger.info(f"  Avg reward: {metrics['avg_reward']:.3f}")

    # compute overall metrics
    if all_results:
        overall_metrics = compute_metrics(all_results)
        logger.info(f"\n{'='*60}")
        logger.info(f"Overall metrics:")
        logger.info(f"  Total episodes: {overall_metrics['num_episodes']}")
        logger.info(f"  Success rate: {overall_metrics['success_rate']:.2%}")
        logger.info(f"  Avg steps: {overall_metrics['avg_steps']:.1f}")
        logger.info(f"  Avg reward: {overall_metrics['avg_reward']:.3f}")
        logger.info(f"{'='*60}\n")

        # save summary
        summary_path = os.path.join(
            cfg.get("log_dir", "logs"),
            f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(summary_path, "w") as f:
            json.dump({
                "metrics": overall_metrics,
                "results": all_results,
            }, f, indent=2)
        logger.info(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
