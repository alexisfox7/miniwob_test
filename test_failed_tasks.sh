#!/bin/bash

# Test all failed tasks from the evaluation report (2 episodes each)

FAILED_TASKS=(
    # Text Input Failures
    "enter-password"
    "enter-text"
    "enter-text-2"
    "generate-number"
    "login-user"
    "login-user-popup"

    # Computation Failures
    "find-greatest"
    "guess-number"
    "odd-or-even"

    # Reading Failures
    "read-table"
    "read-table-2"

    # UI Interaction Failures
    "click-collapsible"
    "click-collapsible-2"
    "click-checkboxes-large"
    "click-checkboxes-soft"

    # Sequence Failures
    "click-button-sequence"
)

echo "Testing $(( ${#FAILED_TASKS[@]} )) failed tasks with 2 episodes each"
echo "================================================"

for task in "${FAILED_TASKS[@]}"; do
    echo ""
    echo "Testing task: $task"
    echo "------------------------"
    .venv/bin/python -m run.agent_loop --task "$task" --num-episodes 2

    # Brief pause between tasks
    sleep 2
done

echo ""
echo "================================================"
echo "Testing complete!"
