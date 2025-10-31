#!/usr/bin/env python3
"""
Visualize MiniWoB++ evaluation results.
"""

import json
import sys
from collections import defaultdict

def visualize_results(eval_file):
    """Load and visualize evaluation results."""
    with open(eval_file, 'r') as f:
        data = json.load(f)

    print("=" * 80)
    print(f"Evaluation Results: {data['timestamp']}")
    print("=" * 80)
    print(f"Model: {data['model']}")
    print(f"Episodes per task: {data['episodes_per_task']}")
    print(f"Max steps: {data['max_steps']}")
    print(f"Status: {data['status']}")
    print()

    # Overall metrics
    overall = data['overall_metrics']
    print("=" * 80)
    print("OVERALL PERFORMANCE")
    print("=" * 80)
    print(f"Total Episodes:  {overall['num_episodes']}")
    print(f"Success Rate:    {overall['success_rate']*100:.1f}% ({overall['num_successes']}/{overall['num_episodes']})")
    print(f"Avg Steps:       {overall['avg_steps']:.2f}")
    print(f"Avg Reward:      {overall['avg_reward']:.3f}")
    print()

    # Group tasks by success rate
    perfect_tasks = []  # 100%
    good_tasks = []     # 66-99%
    medium_tasks = []   # 33-65%
    poor_tasks = []     # 1-32%
    failed_tasks = []   # 0%

    for task in data['tasks']:
        task_name = task['task'].replace('miniwob/', '')
        success_rate = task['success_rate']

        if success_rate == 1.0:
            perfect_tasks.append((task_name, success_rate, task['total_episodes']))
        elif success_rate >= 0.66:
            good_tasks.append((task_name, success_rate, task['total_episodes']))
        elif success_rate >= 0.33:
            medium_tasks.append((task_name, success_rate, task['total_episodes']))
        elif success_rate > 0:
            poor_tasks.append((task_name, success_rate, task['total_episodes']))
        else:
            failed_tasks.append((task_name, success_rate, task['total_episodes']))

    # Display by category
    print("=" * 80)
    print(f"✅ PERFECT TASKS (100% success) - {len(perfect_tasks)} tasks")
    print("=" * 80)
    for name, rate, eps in sorted(perfect_tasks):
        print(f"  {name:40s} 100% ({eps} episodes)")
    print()

    print("=" * 80)
    print(f"🟢 GOOD TASKS (66-99% success) - {len(good_tasks)} tasks")
    print("=" * 80)
    for name, rate, eps in sorted(good_tasks, key=lambda x: -x[1]):
        print(f"  {name:40s} {rate*100:3.0f}% ({eps} episodes)")
    print()

    print("=" * 80)
    print(f"🟡 MEDIUM TASKS (33-65% success) - {len(medium_tasks)} tasks")
    print("=" * 80)
    for name, rate, eps in sorted(medium_tasks, key=lambda x: -x[1]):
        print(f"  {name:40s} {rate*100:3.0f}% ({eps} episodes)")
    print()

    print("=" * 80)
    print(f"🟠 POOR TASKS (1-32% success) - {len(poor_tasks)} tasks")
    print("=" * 80)
    for name, rate, eps in sorted(poor_tasks, key=lambda x: -x[1]):
        print(f"  {name:40s} {rate*100:3.0f}% ({eps} episodes)")
    print()

    print("=" * 80)
    print(f"❌ FAILED TASKS (0% success) - {len(failed_tasks)} tasks")
    print("=" * 80)
    for name, rate, eps in sorted(failed_tasks):
        print(f"  {name:40s}   0% ({eps} episodes)")
    print()

    # Summary bar chart
    print("=" * 80)
    print("SUCCESS RATE DISTRIBUTION")
    print("=" * 80)
    categories = [
        ("100% (Perfect)", len(perfect_tasks), "█"),
        ("66-99% (Good)", len(good_tasks), "▓"),
        ("33-65% (Medium)", len(medium_tasks), "▒"),
        ("1-32% (Poor)", len(poor_tasks), "░"),
        ("0% (Failed)", len(failed_tasks), "·"),
    ]

    total_tasks = sum(count for _, count, _ in categories)
    max_bar_width = 50

    for label, count, char in categories:
        pct = (count / total_tasks * 100) if total_tasks > 0 else 0
        bar_width = int(count / total_tasks * max_bar_width) if total_tasks > 0 else 0
        bar = char * bar_width
        print(f"{label:20s} {bar:50s} {count:2d} ({pct:4.1f}%)")
    print()

    # Task categories analysis
    print("=" * 80)
    print("TASK CATEGORY ANALYSIS")
    print("=" * 80)

    # Categorize by task type
    click_tasks = []
    text_tasks = []
    email_tasks = []
    other_tasks = []

    for task in data['tasks']:
        name = task['task'].replace('miniwob/', '')
        rate = task['success_rate']

        if name.startswith('click-'):
            click_tasks.append((name, rate))
        elif any(x in name for x in ['enter-', 'text', 'password', 'login']):
            text_tasks.append((name, rate))
        elif 'email' in name:
            email_tasks.append((name, rate))
        else:
            other_tasks.append((name, rate))

    def avg_rate(tasks):
        return sum(r for _, r in tasks) / len(tasks) if tasks else 0

    categories_analysis = [
        ("Click tasks", click_tasks, avg_rate(click_tasks)),
        ("Text/Login tasks", text_tasks, avg_rate(text_tasks)),
        ("Email tasks", email_tasks, avg_rate(email_tasks)),
        ("Other tasks", other_tasks, avg_rate(other_tasks)),
    ]

    for category, tasks, avg in categories_analysis:
        if tasks:
            print(f"{category:20s} {len(tasks):2d} tasks, avg {avg*100:5.1f}% success")
    print()

    # Hardest tasks (lowest success rate)
    print("=" * 80)
    print("TOP 10 HARDEST TASKS (Lowest Success Rate)")
    print("=" * 80)
    all_tasks = [(task['task'].replace('miniwob/', ''), task['success_rate'], task['total_episodes'])
                 for task in data['tasks']]
    hardest = sorted(all_tasks, key=lambda x: (x[1], x[0]))[:10]

    for i, (name, rate, eps) in enumerate(hardest, 1):
        print(f"{i:2d}. {name:40s} {rate*100:3.0f}% ({eps} episodes)")
    print()

    # Best tasks (highest success rate)
    print("=" * 80)
    print("TOP 10 EASIEST TASKS (Highest Success Rate)")
    print("=" * 80)
    easiest = sorted(all_tasks, key=lambda x: (-x[1], x[0]))[:10]

    for i, (name, rate, eps) in enumerate(easiest, 1):
        print(f"{i:2d}. {name:40s} {rate*100:3.0f}% ({eps} episodes)")
    print()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_results.py <eval_file.json>")
        sys.exit(1)

    visualize_results(sys.argv[1])
