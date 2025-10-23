#!/usr/bin/env python3
"""
Evaluate agent on all MiniWoB++ tasks.
Generates a comprehensive report of performance across all tasks.

IMPORTANT: Run this with the correct virtual environment:
    source .venv/bin/activate  # NOT venv!
    python evaluate_all_tasks.py
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import yaml

# Verify we're using the right Python environment
try:
    import browsergym.miniwob
except ImportError:
    print("ERROR: browsergym-miniwob not found!")
    print()
    print("Make sure you're using the correct virtual environment:")
    print("  source .venv/bin/activate")
    print("  python evaluate_all_tasks.py")
    print()
    print("Or install browsergym in your current environment:")
    print("  pip install browsergym-miniwob")
    sys.exit(1)

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from run.agent_loop import run_episode, load_config


def get_all_tasks() -> List[str]:
    """Get list of all available MiniWoB++ tasks."""
    miniwob_path = Path(__file__).parent / "miniwob-plusplus" / "miniwob" / "html" / "miniwob"

    if not miniwob_path.exists():
        print(f"Warning: MiniWoB path not found: {miniwob_path}")
        return []

    # Get all .html files and extract task names
    tasks = []
    for html_file in miniwob_path.glob("*.html"):
        task_name = html_file.stem
        tasks.append(task_name)

    return sorted(tasks)


def run_evaluation(
    tasks: List[str],
    num_episodes: int,
    config: Dict,
    output_dir: str = "eval_results"
) -> Dict:
    """
    Run evaluation on specified tasks.

    Args:
        tasks: List of task IDs to evaluate
        num_episodes: Number of episodes per task
        config: Configuration dictionary
        output_dir: Directory to save results

    Returns:
        Dictionary with evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = []
    task_summaries = []

    print("=" * 80)
    print(f"EVALUATING {len(tasks)} TASKS WITH {num_episodes} EPISODES EACH")
    print("=" * 80)

    for task_idx, task_id in enumerate(tasks, 1):
        print(f"\n[{task_idx}/{len(tasks)}] Task: {task_id}")
        print("-" * 80)

        task_results = []

        for episode_num in range(num_episodes):
            try:
                result = run_episode(task_id, config, episode_num)
                task_results.append(result)
                all_results.append(result)

                # Print episode result
                status = "✓ SUCCESS" if result["success"] else "✗ FAIL"
                print(f"  Episode {episode_num + 1}/{num_episodes}: {status} "
                      f"(reward={result['total_reward']:.2f}, steps={result['steps']})")

            except Exception as e:
                print(f"  Episode {episode_num + 1}/{num_episodes}: ERROR - {e}")
                continue

        # Compute task-level metrics
        if task_results:
            successes = sum(1 for r in task_results if r["success"])
            success_rate = successes / len(task_results)
            avg_reward = sum(r["total_reward"] for r in task_results) / len(task_results)
            avg_steps = sum(r["steps"] for r in task_results) / len(task_results)

            task_summary = {
                "task_id": task_id,
                "num_episodes": len(task_results),
                "success_rate": success_rate,
                "avg_reward": avg_reward,
                "avg_steps": avg_steps,
            }
            task_summaries.append(task_summary)

            print(f"\n  Task Summary: {success_rate:.1%} success, "
                  f"avg reward={avg_reward:.3f}, avg steps={avg_steps:.1f}")

    # Compute overall metrics
    if all_results:
        total_successes = sum(1 for r in all_results if r["success"])
        overall_success_rate = total_successes / len(all_results)
        overall_avg_reward = sum(r["total_reward"] for r in all_results) / len(all_results)
        overall_avg_steps = sum(r["steps"] for r in all_results) / len(all_results)
    else:
        overall_success_rate = 0.0
        overall_avg_reward = 0.0
        overall_avg_steps = 0.0

    print("\n" + "=" * 80)
    print("OVERALL RESULTS")
    print("=" * 80)
    print(f"Total Episodes: {len(all_results)}")
    print(f"Success Rate: {overall_success_rate:.1%}")
    print(f"Average Reward: {overall_avg_reward:.3f}")
    print(f"Average Steps: {overall_avg_steps:.1f}")

    # Sort tasks by success rate
    task_summaries.sort(key=lambda x: x["success_rate"], reverse=True)

    print("\n" + "=" * 80)
    print("TASK BREAKDOWN (sorted by success rate)")
    print("=" * 80)
    print(f"{'Task':<40} {'Success Rate':>12} {'Avg Reward':>12} {'Avg Steps':>10}")
    print("-" * 80)
    for summary in task_summaries:
        print(f"{summary['task_id']:<40} "
              f"{summary['success_rate']:>11.1%} "
              f"{summary['avg_reward']:>12.3f} "
              f"{summary['avg_steps']:>10.1f}")

    # Save detailed results
    evaluation_results = {
        "timestamp": timestamp,
        "num_tasks": len(tasks),
        "num_episodes_per_task": num_episodes,
        "total_episodes": len(all_results),
        "overall_metrics": {
            "success_rate": overall_success_rate,
            "avg_reward": overall_avg_reward,
            "avg_steps": overall_avg_steps,
        },
        "task_summaries": task_summaries,
        "all_results": all_results,
        "config": config,
    }

    # Save JSON
    results_file = os.path.join(output_dir, f"evaluation_{timestamp}.json")
    with open(results_file, "w") as f:
        json.dump(evaluation_results, f, indent=2)
    print(f"\n✓ Detailed results saved to: {results_file}")

    # Save CSV summary
    csv_file = os.path.join(output_dir, f"summary_{timestamp}.csv")
    with open(csv_file, "w") as f:
        f.write("task,success_rate,avg_reward,avg_steps,num_episodes\n")
        for summary in task_summaries:
            f.write(f"{summary['task_id']},"
                   f"{summary['success_rate']:.4f},"
                   f"{summary['avg_reward']:.4f},"
                   f"{summary['avg_steps']:.2f},"
                   f"{summary['num_episodes']}\n")
    print(f"✓ CSV summary saved to: {csv_file}")

    return evaluation_results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate agent on MiniWoB++ tasks"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=None,
        help="Specific tasks to evaluate (default: all)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=5,
        help="Number of episodes per task (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="eval_results",
        help="Directory to save results (default: eval_results)",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default=None,
        help="Only run tasks containing this string (e.g., 'click' for click-* tasks)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N tasks (useful for quick testing)",
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Determine tasks to evaluate
    if args.tasks:
        tasks = args.tasks
    else:
        tasks = get_all_tasks()

        # Apply filter if specified
        if args.filter:
            tasks = [t for t in tasks if args.filter.lower() in t.lower()]
            print(f"Filtered to {len(tasks)} tasks containing '{args.filter}'")

        # Apply limit if specified
        if args.limit:
            tasks = tasks[:args.limit]
            print(f"Limited to first {len(tasks)} tasks")

    if not tasks:
        print("No tasks found to evaluate!")
        return

    # Run evaluation
    results = run_evaluation(
        tasks=tasks,
        num_episodes=args.num_episodes,
        config=config,
        output_dir=args.output_dir,
    )

    # Print final summary
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Tasks evaluated: {results['num_tasks']}")
    print(f"Total episodes: {results['total_episodes']}")
    print(f"Overall success rate: {results['overall_metrics']['success_rate']:.1%}")
    print(f"Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
