#!/usr/bin/env python3
"""
Create visual charts for MiniWoB++ evaluation results.
"""

import json
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict
import numpy as np

def create_visualizations(eval_file, output_prefix="eval_viz"):
    """Create visualization charts from evaluation results."""
    with open(eval_file, 'r') as f:
        data = json.load(f)

    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')

    # Figure 1: Overall Success Rate Distribution
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Pie chart of task categories
    categories = {
        'Perfect (100%)': 0,
        'Good (66-99%)': 0,
        'Medium (33-65%)': 0,
        'Poor (1-32%)': 0,
        'Failed (0%)': 0
    }

    for task in data['tasks']:
        rate = task['success_rate']
        if rate == 1.0:
            categories['Perfect (100%)'] += 1
        elif rate >= 0.66:
            categories['Good (66-99%)'] += 1
        elif rate >= 0.33:
            categories['Medium (33-65%)'] += 1
        elif rate > 0:
            categories['Poor (1-32%)'] += 1
        else:
            categories['Failed (0%)'] += 1

    colors = ['#2ecc71', '#27ae60', '#f39c12', '#e67e22', '#e74c3c']
    explode = (0.05, 0, 0, 0, 0.05)  # Explode perfect and failed

    ax1.pie(categories.values(), labels=categories.keys(), autopct='%1.1f%%',
            colors=colors, explode=explode, startangle=90, textprops={'fontsize': 11})
    ax1.set_title(f'Task Success Distribution\n({len(data["tasks"])} total tasks)',
                  fontsize=14, fontweight='bold')

    # Bar chart of category counts
    ax2.bar(range(len(categories)), categories.values(),
            color=colors, edgecolor='black', linewidth=1.5)
    ax2.set_xticks(range(len(categories)))
    ax2.set_xticklabels(categories.keys(), rotation=45, ha='right')
    ax2.set_ylabel('Number of Tasks', fontsize=12, fontweight='bold')
    ax2.set_title('Task Count by Success Category', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for i, v in enumerate(categories.values()):
        ax2.text(i, v + 0.5, str(v), ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_distribution.png")
    plt.close()

    # Figure 2: Task Category Performance
    fig2, ax = plt.subplots(figsize=(14, 8))

    # Categorize tasks
    categories_tasks = {
        'Click': [],
        'Text/Login': [],
        'Email': [],
        'Navigation': [],
        'Other': []
    }

    for task in data['tasks']:
        name = task['task'].replace('miniwob/', '')
        rate = task['success_rate']

        if name.startswith('click-'):
            categories_tasks['Click'].append(rate)
        elif any(x in name for x in ['enter-', 'text', 'password', 'login']):
            categories_tasks['Text/Login'].append(rate)
        elif 'email' in name:
            categories_tasks['Email'].append(rate)
        elif any(x in name for x in ['tab', 'menu', 'scroll', 'focus']):
            categories_tasks['Navigation'].append(rate)
        else:
            categories_tasks['Other'].append(rate)

    # Create box plot
    data_to_plot = [rates for rates in categories_tasks.values() if rates]
    labels = [f"{cat}\n({len(rates)} tasks)"
              for cat, rates in categories_tasks.items() if rates]

    bp = ax.boxplot(data_to_plot, tick_labels=labels, patch_artist=True,
                    showmeans=True, meanline=True)

    # Color the boxes
    box_colors = ['#3498db', '#e74c3c', '#9b59b6', '#f39c12', '#95a5a6']
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Style the plot
    ax.set_ylabel('Success Rate', fontsize=12, fontweight='bold')
    ax.set_title('Task Category Performance Distribution', fontsize=14, fontweight='bold')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50% baseline')

    # Add legend for mean/median
    mean_patch = mpatches.Patch(color='green', label='Mean')
    median_patch = mpatches.Patch(color='orange', label='Median')
    ax.legend(handles=[mean_patch, median_patch], loc='lower right')

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_categories.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_categories.png")
    plt.close()

    # Figure 3: Top/Bottom Tasks
    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))

    # Get all tasks sorted by success rate
    all_tasks = [(task['task'].replace('miniwob/', ''), task['success_rate'])
                 for task in data['tasks']]
    all_tasks_sorted = sorted(all_tasks, key=lambda x: x[1])

    # Bottom 15 tasks
    bottom_15 = all_tasks_sorted[:15]
    bottom_names = [name[:30] for name, _ in bottom_15]
    bottom_rates = [rate * 100 for _, rate in bottom_15]

    y_pos = np.arange(len(bottom_names))
    colors_bottom = ['#e74c3c' if r == 0 else '#e67e22' for r in bottom_rates]

    ax1.barh(y_pos, bottom_rates, color=colors_bottom, edgecolor='black', linewidth=1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(bottom_names, fontsize=9)
    ax1.set_xlabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Bottom 15 Tasks (Hardest)', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 100)
    ax1.grid(axis='x', alpha=0.3)

    # Add percentage labels
    for i, v in enumerate(bottom_rates):
        ax1.text(v + 1, i, f'{v:.0f}%', va='center', fontsize=8)

    # Top 15 tasks
    top_15 = all_tasks_sorted[-15:][::-1]
    top_names = [name[:30] for name, _ in top_15]
    top_rates = [rate * 100 for _, rate in top_15]

    y_pos = np.arange(len(top_names))
    colors_top = ['#2ecc71' if r == 100 else '#27ae60' for r in top_rates]

    ax2.barh(y_pos, top_rates, color=colors_top, edgecolor='black', linewidth=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_names, fontsize=9)
    ax2.set_xlabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Top 15 Tasks (Easiest)', fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 105)
    ax2.grid(axis='x', alpha=0.3)

    # Add percentage labels
    for i, v in enumerate(top_rates):
        ax2.text(v + 1, i, f'{v:.0f}%', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_top_bottom.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_top_bottom.png")
    plt.close()

    # Figure 4: Success Rate Heatmap
    fig4, ax = plt.subplots(figsize=(14, 12))

    # Group tasks by prefix
    task_groups = defaultdict(list)
    for task in data['tasks']:
        name = task['task'].replace('miniwob/', '')
        prefix = name.split('-')[0] if '-' in name else name
        task_groups[prefix].append((name, task['success_rate']))

    # Sort groups and create matrix
    sorted_groups = sorted(task_groups.items(), key=lambda x: np.mean([r for _, r in x[1]]))

    # Create heatmap data
    max_tasks = max(len(tasks) for _, tasks in sorted_groups)
    heatmap_data = np.full((len(sorted_groups), max_tasks), np.nan)
    task_labels = []
    group_labels = []

    for i, (group, tasks) in enumerate(sorted_groups):
        group_labels.append(f"{group} ({len(tasks)})")
        for j, (name, rate) in enumerate(sorted(tasks, key=lambda x: x[1])):
            heatmap_data[i, j] = rate
            if i == 0:  # Only for first row
                task_labels.append(name[:20])

    # Plot heatmap
    im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    # Set ticks and labels
    ax.set_yticks(np.arange(len(group_labels)))
    ax.set_yticklabels(group_labels, fontsize=9)
    ax.set_xlabel('Tasks within Category', fontsize=12, fontweight='bold')
    ax.set_title('Task Success Rate Heatmap by Category', fontsize=14, fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Success Rate', rotation=270, labelpad=20, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_prefix}_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_heatmap.png")
    plt.close()

    # Figure 5: Overall Summary Dashboard
    fig5 = plt.figure(figsize=(16, 10))
    gs = fig5.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Overall metrics (top center)
    ax1 = fig5.add_subplot(gs[0, :])
    ax1.axis('off')

    overall = data['overall_metrics']
    summary_text = f"""
    MODEL: {data['model']}

    OVERALL PERFORMANCE
    Total Episodes: {overall['num_episodes']}
    Success Rate: {overall['success_rate']*100:.1f}% ({overall['num_successes']}/{overall['num_episodes']})
    Average Steps: {overall['avg_steps']:.2f}
    Average Reward: {overall['avg_reward']:.3f}
    """

    ax1.text(0.5, 0.5, summary_text, ha='center', va='center',
             fontsize=14, fontweight='bold', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax1.set_title('Evaluation Summary', fontsize=16, fontweight='bold', pad=20)

    # Success/Failure pie (middle left)
    ax2 = fig5.add_subplot(gs[1, 0])
    success_data = [overall['num_successes'], overall['num_failures']]
    ax2.pie(success_data, labels=['Success', 'Failure'], autopct='%1.1f%%',
            colors=['#2ecc71', '#e74c3c'], startangle=90, textprops={'fontsize': 11})
    ax2.set_title('Success vs Failure', fontsize=12, fontweight='bold')

    # Category performance (middle center)
    ax3 = fig5.add_subplot(gs[1, 1])
    cat_names = ['Click', 'Text/Login', 'Email', 'Nav', 'Other']
    cat_rates = []
    for cat_key, cat_tasks in categories_tasks.items():
        if cat_tasks:
            short_name = cat_key.split('/')[0] if '/' in cat_key else cat_key[:4]
            cat_rates.append(np.mean(cat_tasks) * 100)

    bars = ax3.bar(cat_names[:len(cat_rates)], cat_rates,
                   color=['#3498db', '#e74c3c', '#9b59b6', '#f39c12', '#95a5a6'][:len(cat_rates)],
                   edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('Avg Success Rate (%)', fontsize=10, fontweight='bold')
    ax3.set_title('Category Performance', fontsize=12, fontweight='bold')
    ax3.set_ylim(0, 100)
    ax3.grid(axis='y', alpha=0.3)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.0f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Task difficulty distribution (middle right)
    ax4 = fig5.add_subplot(gs[1, 2])
    difficulty_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    difficulty_labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
    all_rates = [task['success_rate'] for task in data['tasks']]

    n, bins, patches = ax4.hist(all_rates, bins=difficulty_bins, edgecolor='black')
    # Color each bar based on bin
    colors = ['#e74c3c', '#e67e22', '#f39c12', '#27ae60', '#2ecc71']
    for i, patch in enumerate(patches):
        patch.set_facecolor(colors[i])

    ax4.set_xlabel('Success Rate Range', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Number of Tasks', fontsize=10, fontweight='bold')
    ax4.set_title('Task Difficulty Distribution', fontsize=12, fontweight='bold')
    ax4.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax4.set_xticklabels(difficulty_labels, rotation=45, ha='right', fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    # Top 5 best tasks (bottom left)
    ax5 = fig5.add_subplot(gs[2, 0])
    ax5.axis('off')
    top_5 = sorted(all_tasks, key=lambda x: -x[1])[:5]
    top_5_text = "TOP 5 EASIEST:\n\n" + "\n".join([f"{i+1}. {name[:25]}: {rate*100:.0f}%"
                                                    for i, (name, rate) in enumerate(top_5)])
    ax5.text(0.1, 0.5, top_5_text, ha='left', va='center',
             fontsize=10, family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.6))

    # Bottom 5 worst tasks (bottom center)
    ax6 = fig5.add_subplot(gs[2, 1])
    ax6.axis('off')
    bottom_5 = sorted(all_tasks, key=lambda x: x[1])[:5]
    bottom_5_text = "TOP 5 HARDEST:\n\n" + "\n".join([f"{i+1}. {name[:25]}: {rate*100:.0f}%"
                                                       for i, (name, rate) in enumerate(bottom_5)])
    ax6.text(0.1, 0.5, bottom_5_text, ha='left', va='center',
             fontsize=10, family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.6))

    # Steps distribution (bottom right)
    ax7 = fig5.add_subplot(gs[2, 2])
    avg_steps = [task['avg_length'] for task in data['tasks']]
    ax7.hist(avg_steps, bins=15, edgecolor='black', color='#3498db', alpha=0.7)
    ax7.axvline(overall['avg_steps'], color='red', linestyle='--',
                linewidth=2, label=f'Mean: {overall["avg_steps"]:.2f}')
    ax7.set_xlabel('Average Steps', fontsize=10, fontweight='bold')
    ax7.set_ylabel('Number of Tasks', fontsize=10, fontweight='bold')
    ax7.set_title('Steps Distribution', fontsize=12, fontweight='bold')
    ax7.legend()
    ax7.grid(axis='y', alpha=0.3)

    plt.suptitle(f'MiniWoB++ Evaluation Dashboard - {data["timestamp"]}',
                 fontsize=18, fontweight='bold', y=0.995)

    plt.savefig(f'{output_prefix}_dashboard.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_prefix}_dashboard.png")
    plt.close()

    print("\n✅ All visualizations created successfully!")
    print(f"\nGenerated files:")
    print(f"  1. {output_prefix}_distribution.png - Task success distribution")
    print(f"  2. {output_prefix}_categories.png - Category performance box plots")
    print(f"  3. {output_prefix}_top_bottom.png - Top and bottom 15 tasks")
    print(f"  4. {output_prefix}_heatmap.png - Success rate heatmap by category")
    print(f"  5. {output_prefix}_dashboard.png - Complete overview dashboard")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_results_charts.py <eval_file.json> [output_prefix]")
        print("\nExample:")
        print("  python visualize_results_charts.py logs/evaluations/eval_20251029_000222.json")
        sys.exit(1)

    eval_file = sys.argv[1]
    output_prefix = sys.argv[2] if len(sys.argv) > 2 else "eval_viz"

    try:
        create_visualizations(eval_file, output_prefix)
    except Exception as e:
        print(f"❌ Error creating visualizations: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
