#!/bin/bash
# Script to revert the agent prompt changes (restore drag functionality)

echo "Reverting agent prompt to include drag functionality..."
mv /Users/alexisfox/miniwob_test/agents/qwen3vl_agent.py.backup_before_scroll_test /Users/alexisfox/miniwob_test/agents/qwen3vl_agent.py
echo "✅ Reverted! Drag functionality restored."
echo ""
echo "To re-apply the scroll-only change, restore from backup:"
echo "  cp agents/qwen3vl_agent.py.backup_before_scroll_test agents/qwen3vl_agent.py"
