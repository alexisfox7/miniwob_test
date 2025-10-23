"""
PyAutoGUI to MiniWoB++ Action Executor.
Parses pyautogui-style commands and converts them to MiniWoB++ action dictionaries.
"""

import re
from typing import List, Dict


def parse_pyautogui_to_env(actions: List[str], screen_w: int, screen_h: int) -> List[Dict]:
    """
    Parse pyautogui command strings into MiniWoB++ environment actions.

    Args:
        actions: List of pyautogui command strings (e.g., "pyautogui.click(842, 731)")
        screen_w: Screen width in pixels
        screen_h: Screen height in pixels

    Returns:
        List of action dictionaries with format:
            {"type": "click", "x": int, "y": int}
            {"type": "type", "text": str}
            {"type": "scroll", "dy": int}
            {"type": "key", "keys": List[str]}
            {"type": "wait", "time": float}
            {"type": "terminate"}
    """
    env_actions = []

    for action_str in actions:
        action_str = action_str.strip()

        # Handle special tokens
        if action_str == "DONE":
            env_actions.append({"type": "terminate"})
            break  # Stop processing after terminate

        if action_str == "WAIT":
            env_actions.append({"type": "wait", "time": 0.5})
            continue

        # Parse pyautogui commands
        action_dict = _parse_pyautogui_command(action_str, screen_w, screen_h)
        if action_dict:
            env_actions.append(action_dict)

    return env_actions


def _parse_pyautogui_command(cmd: str, screen_w: int, screen_h: int) -> Dict:
    """Parse a single pyautogui command into an action dict."""

    # Click actions: pyautogui.click(x, y)
    match = re.match(r'pyautogui\.click\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y}

    # Right click: pyautogui.rightClick(x, y)
    match = re.match(r'pyautogui\.rightClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y, "button": "right"}

    # Double click: pyautogui.doubleClick(x, y)
    match = re.match(r'pyautogui\.doubleClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        # We'll send two click actions
        return {"type": "click", "x": x, "y": y, "double": True}

    # Middle click: pyautogui.middleClick(x, y)
    match = re.match(r'pyautogui\.middleClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y, "button": "middle"}

    # Typewrite: pyautogui.typewrite('text')
    match = re.match(r"pyautogui\.typewrite\(['\"](.+?)['\"]\)", cmd)
    if match:
        text = match.group(1)
        return {"type": "type", "text": text}

    # Press key: pyautogui.press('key')
    match = re.match(r"pyautogui\.press\(['\"](.+?)['\"]\)", cmd)
    if match:
        key = match.group(1)
        return {"type": "key", "keys": [key]}

    # Hotkey: pyautogui.hotkey('key1', 'key2', ...)
    match = re.match(r"pyautogui\.hotkey\((.*?)\)", cmd)
    if match:
        keys_str = match.group(1)
        # Parse the keys
        keys = [k.strip().strip("'\"") for k in keys_str.split(',')]
        return {"type": "key", "keys": keys}

    # Scroll: pyautogui.scroll(pixels)
    match = re.match(r'pyautogui\.scroll\((-?\d+)\)', cmd)
    if match:
        pixels = int(match.group(1))
        return {"type": "scroll", "dy": pixels}

    # Move to: pyautogui.moveTo(x, y)
    match = re.match(r'pyautogui\.moveTo\((\d+),\s*(\d+)\)', cmd)
    if match:
        # MiniWoB++ doesn't really support pure mouse moves without clicks
        # We can ignore these or convert to a hover if the env supports it
        # For now, we'll skip pure moves
        return None

    # Drag to: pyautogui.dragTo(x, y, duration=...)
    match = re.match(r'pyautogui\.dragTo\((\d+),\s*(\d+)(?:,\s*duration=[\d.]+)?\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "drag", "x": x, "y": y}

    # If no match, return None
    return None
