"""
Episode Metrics and Logging.
Tracks episode performance including steps, rewards, and success status.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any


class EpisodeMeter:
    """Tracks metrics for a single episode."""

    def __init__(self, task_id: str, log_dir: str = "logs", episode_num: int = 0):
        """
        Initialize episode meter.

        Args:
            task_id: The task being executed
            log_dir: Directory to save logs (will create episodes/ subdirectory)
            episode_num: Episode number for this task
        """
        self.task_id = task_id
        self.episode_num = episode_num
        # Store episodes in a dedicated subdirectory
        self.log_dir = os.path.join(log_dir, "episodes")
        self.steps: List[Dict] = []
        self.total_reward = 0.0
        self.episode_start = datetime.now()
        self.success = False

        # Create episode log directory
        os.makedirs(self.log_dir, exist_ok=True)

    def log_step(self, step_num: int, action: Dict, obs: Dict):
        """
        Log a single step.

        Args:
            step_num: The step number
            action: The action taken
            obs: The observation received
        """
        step_data = {
            "step": step_num,
            "action": action,
            "reward": obs.get("reward", 0.0),
            "done": obs.get("done", False),
            "info": obs.get("info", {}),
        }

        self.steps.append(step_data)
        self.total_reward += obs.get("reward", 0.0)

        # Update success status
        if obs.get("info", {}).get("success"):
            self.success = True

    def finish(self) -> Dict:
        """
        Finish the episode and compute final metrics.

        Returns:
            Dictionary with episode results
        """
        episode_duration = (datetime.now() - self.episode_start).total_seconds()

        # Determine success
        # MiniWoB++ typically gives reward of 1.0 for success, 0.0 or negative for failure
        if not self.success:
            # Check if total reward indicates success (any positive reward counts as success)
            self.success = self.total_reward > 0

        # Check last step's info for success flag
        if self.steps:
            last_step = self.steps[-1]
            if last_step.get("info", {}).get("success"):
                self.success = True

        result = {
            "task_id": self.task_id,
            "steps": len(self.steps),
            "total_reward": self.total_reward,
            "success": self.success,
            "duration_seconds": episode_duration,
            "timestamp": self.episode_start.isoformat(),
        }

        # Save detailed log
        self._save_log(result)

        return result

    def _save_log(self, result: Dict):
        """Save detailed episode log to file."""
        timestamp = self.episode_start.strftime("%Y%m%d_%H%M%S_%f")
        # Clean task_id for use in filename (replace / and other invalid chars)
        clean_task_id = self.task_id.replace('/', '_').replace('\\', '_').replace('.yaml', '')
        # Include episode number in filename for easy identification
        log_filename = f"{clean_task_id}_ep{self.episode_num:03d}_{timestamp}.json"
        log_path = os.path.join(self.log_dir, log_filename)

        log_data = {
            "episode": self.episode_num,
            "result": result,
            "steps": self.steps,
        }

        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2)


def compute_metrics(results: List[Dict]) -> Dict[str, Any]:
    """
    Compute aggregate metrics from multiple episode results.

    Args:
        results: List of episode result dictionaries

    Returns:
        Dictionary with aggregate metrics
    """
    if not results:
        return {
            "num_episodes": 0,
            "success_rate": 0.0,
            "avg_steps": 0.0,
            "avg_reward": 0.0,
        }

    num_episodes = len(results)
    num_successes = sum(1 for r in results if r.get("success", False))
    total_steps = sum(r.get("steps", 0) for r in results)
    total_reward = sum(r.get("total_reward", 0.0) for r in results)

    return {
        "num_episodes": num_episodes,
        "success_rate": num_successes / num_episodes,
        "avg_steps": total_steps / num_episodes,
        "avg_reward": total_reward / num_episodes,
        "num_successes": num_successes,
        "num_failures": num_episodes - num_successes,
    }
