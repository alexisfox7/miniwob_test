#!/bin/bash
# Evaluate all previously failed tasks with 1 episode each

echo "🔄 Evaluating All Previously Failed Tasks (1 episode each)"
echo "==========================================================="
echo ""

# Text Input Failures
echo "📝 TEXT INPUT TASKS"
tasks_text=(
    "enter-password"
    "enter-text"
    "enter-text-2"
    "generate-number"
    "login-user"
    "login-user-popup"
    "scroll-text"
    "scroll-text-2"
)

for task in "${tasks_text[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Dropdown/Select Failures
echo ""
echo "📋 DROPDOWN/SELECT TASKS"
tasks_dropdown=(
    "click-scroll-list"
    "use-autocomplete"
    "use-spinner"
)

for task in "${tasks_dropdown[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Email Task Failures
echo ""
echo "📧 EMAIL TASKS"
tasks_email=(
    "email-inbox-forward"
    "email-inbox-forward-nl"
    "email-inbox-forward-nl-turk"
    "email-inbox-nl-turk"
    "email-inbox-noscroll"
    "email-inbox-reply"
)

for task in "${tasks_email[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# UI Interaction Failures
echo ""
echo "🖱️  UI INTERACTION TASKS"
tasks_ui=(
    "click-collapsible"
    "click-collapsible-2"
    "click-checkboxes-large"
    "click-checkboxes-soft"
    "highlight-text"
    "highlight-text-2"
    "resize-textarea"
)

for task in "${tasks_ui[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Sequence & Multi-Step Failures
echo ""
echo "🔄 SEQUENCE/MULTI-STEP TASKS"
tasks_sequence=(
    "click-button-sequence"
    "multi-layouts"
    "multi-orderings"
)

for task in "${tasks_sequence[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Copy/Paste Failures
echo ""
echo "📋 COPY/PASTE TASKS"
tasks_copy=(
    "copy-paste"
    "copy-paste-2"
)

for task in "${tasks_copy[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Computation Failures
echo ""
echo "🔢 COMPUTATION TASKS"
tasks_computation=(
    "find-greatest"
    "guess-number"
    "odd-or-even"
)

for task in "${tasks_computation[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

# Reading & Data Extraction
echo ""
echo "📊 READING/DATA EXTRACTION TASKS"
tasks_reading=(
    "read-table"
    "read-table-2"
)

for task in "${tasks_reading[@]}"; do
    echo "Testing: $task"
    python -m run.agent_loop --task "$task" --num-episodes 1
done

echo ""
echo "✅ Evaluation Complete!"
echo "Results saved to debug/logs/evaluations/"
