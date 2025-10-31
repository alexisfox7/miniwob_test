#!/bin/bash
# Retest previously failed tasks to see if issues persist

echo "🔄 Retesting Failed Tasks from Previous Evaluation"
echo "=================================================="
echo ""

# Text input failures
echo "Testing text input tasks..."
python -m run.agent_loop --tasks "enter-text" --num-episodes 3

echo ""
echo "Testing password entry..."
python -m run.agent_loop --tasks "enter-password" --num-episodes 3

echo ""
echo "Testing login..."
python -m run.agent_loop --tasks "login-user" --num-episodes 3

# Dropdown failures
echo ""
echo "Testing autocomplete dropdown..."
python -m run.agent_loop --tasks "use-autocomplete" --num-episodes 3

# Copy/paste failures
echo ""
echo "Testing copy-paste..."
python -m run.agent_loop --tasks "copy-paste" --num-episodes 3

# Computation failures
echo ""
echo "Testing find-greatest..."
python -m run.agent_loop --tasks "find-greatest" --num-episodes 3

echo ""
echo "Testing odd-or-even..."
python -m run.agent_loop --tasks "odd-or-even" --num-episodes 3

# Collapsible UI failures
echo ""
echo "Testing click-collapsible..."
python -m run.agent_loop --tasks "click-collapsible" --num-episodes 3

# Button sequence
echo ""
echo "Testing click-button-sequence..."
python -m run.agent_loop --tasks "click-button-sequence" --num-episodes 3

echo ""
echo "✅ Retest Complete!"
echo "Check debug/logs/evaluations/ for results"
