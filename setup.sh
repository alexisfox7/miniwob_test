#!/bin/bash
# Setup script for MiniWoB++ environment

echo "Installing Python dependencies..."
pip install -r requirements.txt

echo ""
echo "Installing Playwright browsers..."
playwright install chromium

echo ""
echo "Setup complete! You can now run:"
echo "  python -m run.agent_loop --task click-button-v1"
