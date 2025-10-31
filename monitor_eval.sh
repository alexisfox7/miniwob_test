#!/bin/bash
# Monitor evaluation progress in real-time

eval_file=$(ls -t logs/evaluations/eval_*.json 2>/dev/null | head -1)

if [ -z "$eval_file" ]; then
    echo "❌ No evaluation file found in logs/evaluations/"
    echo ""
    echo "Start an evaluation first:"
    echo "  python -m run.agent_loop --use-envlist --num-episodes 5"
    exit 1
fi

echo "📊 Monitoring: $eval_file"
echo ""

while true; do
    clear
    echo "============================================================"
    echo "           Evaluation Progress Monitor"
    echo "============================================================"
    echo ""

    status=$(jq -r '.status' "$eval_file" 2>/dev/null || echo "unknown")
    completed=$(jq -r '.completed_tasks' "$eval_file" 2>/dev/null || echo "0")
    total=$(jq -r '.total_tasks' "$eval_file" 2>/dev/null || echo "?")
    success_rate=$(jq -r '(.overall_metrics.success_rate * 100) | floor' "$eval_file" 2>/dev/null || echo "0")
    num_episodes=$(jq -r '.overall_metrics.num_episodes' "$eval_file" 2>/dev/null || echo "0")

    # Calculate percentage
    if [ "$total" != "?" ] && [ "$total" -gt 0 ]; then
        percent=$((completed * 100 / total))
    else
        percent=0
    fi

    echo "Status:          $status"
    echo "Progress:        $completed/$total tasks ($percent%)"
    echo "Episodes so far: $num_episodes"
    echo "Success Rate:    ${success_rate}%"
    echo ""

    # Progress bar
    bar_width=50
    filled=$((percent * bar_width / 100))
    empty=$((bar_width - filled))
    printf "["
    printf "%${filled}s" | tr ' ' '█'
    printf "%${empty}s" | tr ' ' '░'
    printf "] $percent%%\n"
    echo ""

    echo "------------------------------------------------------------"
    echo "Recently Completed Tasks:"
    echo "------------------------------------------------------------"
    jq -r '.tasks[-5:] | .[] | "  \(.task): \(.success_rate * 100 | floor)% success (\(.total_episodes) episodes)"' "$eval_file" 2>/dev/null || echo "  (none yet)"

    if [ "$status" = "complete" ]; then
        echo ""
        echo "============================================================"
        echo "✅ Evaluation Complete!"
        echo "============================================================"
        echo ""
        jq -r '"Total tasks: \(.total_tasks)\nTotal episodes: \(.overall_metrics.num_episodes)\nOverall success rate: \((.overall_metrics.success_rate * 100) | floor)%\nAvg steps: \(.overall_metrics.avg_steps)\nAvg reward: \(.overall_metrics.avg_reward)"' "$eval_file"
        echo ""
        echo "Report saved: $eval_file"
        break
    fi

    echo ""
    echo "Press Ctrl+C to stop monitoring (evaluation will continue)"
    sleep 5
done
