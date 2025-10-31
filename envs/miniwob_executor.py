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
            {"type": "scroll", "x": int, "y": int, "dy": int}
            {"type": "drag", "from_x": int, "from_y": int, "to_x": int, "to_y": int}
            {"type": "key", "keys": List[str]}
            {"type": "wait", "time": float}
            {"type": "terminate"}
    """
    env_actions = []
    last_move_coords = None  # Track last moveTo coordinates for scroll/drag

    for action_str in actions:
        action_str = action_str.strip()

        # special tokens
        if action_str == "DONE":
            env_actions.append({"type": "terminate"})
            break

        if action_str == "WAIT":
            env_actions.append({"type": "wait", "time": 0.5})
            continue

        # parse command
        action_dict = _parse_pyautogui_command(action_str, screen_w, screen_h, last_move_coords)
        if action_dict:
            # Update last_move_coords if this was a moveTo
            if action_dict.get("type") == "move":
                last_move_coords = (action_dict["x"], action_dict["y"])
                # Don't add move actions to the list, just track them
                continue
            env_actions.append(action_dict)

    return env_actions


def _parse_pyautogui_command(cmd: str, screen_w: int, screen_h: int, last_move_coords=None) -> Dict:
    """Parse a single pyautogui command into an action dict."""

    # click
    match = re.match(r'pyautogui\.click\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y}

    # right click
    match = re.match(r'pyautogui\.rightClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y, "button": "right"}

    # double click
    match = re.match(r'pyautogui\.doubleClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y, "double": True}

    # middle click
    match = re.match(r'pyautogui\.middleClick\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "click", "x": x, "y": y, "button": "middle"}

    # typewrite
    match = re.match(r"pyautogui\.typewrite\(['\"](.+?)['\"]\)", cmd)
    if match:
        text = match.group(1)
        return {"type": "type", "text": text}

    # press key
    match = re.match(r"pyautogui\.press\(['\"](.+?)['\"]\)", cmd)
    if match:
        key = match.group(1)
        return {"type": "key", "keys": [key]}

    # hotkey
    match = re.match(r"pyautogui\.hotkey\((.*?)\)", cmd)
    if match:
        keys_str = match.group(1)
        keys = [k.strip().strip("'\"") for k in keys_str.split(',')]
        return {"type": "key", "keys": keys}

    # scroll - use last moveTo coords if available
    match = re.match(r'pyautogui\.scroll\((-?\d+)\)', cmd)
    if match:
        pixels = int(match.group(1))
        result = {"type": "scroll", "dy": pixels}
        if last_move_coords:
            result["x"] = last_move_coords[0]
            result["y"] = last_move_coords[1]
        return result

    # move - track coordinates for subsequent scroll/drag
    match = re.match(r'pyautogui\.moveTo\((\d+),\s*(\d+)\)', cmd)
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return {"type": "move", "x": x, "y": y}

    # drag - use last moveTo as start coords
    match = re.match(r'pyautogui\.dragTo\((\d+),\s*(\d+)(?:,\s*duration=[\d.]+)?\)', cmd)
    if match:
        to_x, to_y = int(match.group(1)), int(match.group(2))
        result = {"type": "drag", "to_x": to_x, "to_y": to_y}
        if last_move_coords:
            result["from_x"] = last_move_coords[0]
            result["from_y"] = last_move_coords[1]
        return result

    return None
