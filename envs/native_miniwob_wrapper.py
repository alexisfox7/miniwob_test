"""
Native MiniWoB++ Environment Wrapper.
Uses the native miniwob library which supports coordinate-based actions.
"""

import io
import json
from typing import Dict, Tuple
import numpy as np
from PIL import Image
from miniwob.environment import MiniWoBEnvironment
from miniwob.action import ActionTypes


class NativeMiniWoBWrapper:
    """Wrapper for native MiniWoB++ that provides screenshot and instruction interface."""

    def __init__(self, task_id: str, seed: int = 0, headless: bool = False):
        """
        Initialize native MiniWoB++ environment wrapper.

        Args:
            task_id: The MiniWoB++ task identifier (e.g., "click-button")
            seed: Random seed for reproducibility
            headless: Whether to run browser in headless mode
        """
        self.task_id = task_id
        self.seed = seed
        self.headless = headless

        # Determine base URL for MiniWoB++ HTML files
        import os
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        base_url = f"file://{project_root}/miniwob-plusplus/miniwob/html/miniwob/"

        # Create environment
        # render_mode=None for headless, "human" to show browser
        render_mode = None if headless else "human"
        self.env = MiniWoBEnvironment(
            subdomain=task_id,
            render_mode=render_mode,
            base_url=base_url,
            action_space_config="all_supported",
            wait_ms=100  # Wait 100ms after each action for page to process
        )

        self.current_obs = None
        self.last_reward = 0.0
        self.done = False

    def reset(self) -> Dict:
        """
        Reset the environment and return initial observation.

        Returns:
            Dictionary containing:
                - instruction: str, task instruction
                - screenshot: bytes, PNG screenshot
                - screen_width: int, screenshot width
                - screen_height: int, screenshot height
                - info: dict, additional info
        """
        # Reset the environment - returns (obs, info) tuple
        obs, info = self.env.reset(seed=self.seed)
        self.current_obs = obs
        self.done = False
        self.last_reward = 0.0

        # Get instruction from observation
        instruction = obs.get('utterance', '')

        # Get screenshot
        screenshot_bytes = self._get_screenshot()

        # Get dimensions
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size

        # Filter out non-JSON-serializable fields from info
        filtered_info = {}
        for key, value in info.items():
            if key not in ['dom_elements']:  # Skip DOM elements
                try:
                    json.dumps(value)  # Test if serializable
                    filtered_info[key] = value
                except (TypeError, ValueError):
                    pass  # Skip non-serializable values

        return {
            "instruction": instruction,
            "screenshot": screenshot_bytes,
            "screen_width": width,
            "screen_height": height,
            "info": filtered_info,
        }

    def step(self, action: Dict) -> Dict:
        """
        Execute an action in the environment.

        Args:
            action: Dictionary with keys:
                - type: str, action type ("click", "type", "key", etc.)
                - Additional fields depending on action type

        Returns:
            Dictionary containing observation, reward, done, info
        """
        # Handle special actions
        if action.get("type") == "wait":
            import time
            time.sleep(action.get("time", 0.5))
            screenshot_bytes = self._get_screenshot()
            img = Image.open(io.BytesIO(screenshot_bytes))
            width, height = img.size
            return {
                "instruction": self.current_obs.get('utterance', '') if self.current_obs else "",
                "screenshot": screenshot_bytes,
                "screen_width": width,
                "screen_height": height,
                "reward": self.last_reward,
                "done": self.done,
                "info": {},
            }

        if action.get("type") == "terminate":
            # When agent wants to terminate, send a NONE action to let environment
            # check if task is complete and update reward accordingly
            # Add a small delay to let the page process the last action
            import time
            import numpy as np
            time.sleep(0.5)  # Wait 500ms for page to process
            miniwob_action = {"action_type": 0}  # NONE action
            obs, reward, terminated, truncated, info = self.env.step(miniwob_action)

            self.current_obs = obs
            self.last_reward = reward
            self.done = True  # Force done even if env doesn't mark it

            screenshot_bytes = self._get_screenshot()
            img = Image.open(io.BytesIO(screenshot_bytes))
            width, height = img.size

            # Filter out non-JSON-serializable fields from info
            filtered_info = {}
            for key, value in info.items():
                if key not in ['dom_elements']:
                    try:
                        json.dumps(value)
                        filtered_info[key] = value
                    except (TypeError, ValueError):
                        pass

            return {
                "instruction": obs.get('utterance', ''),
                "screenshot": screenshot_bytes,
                "screen_width": width,
                "screen_height": height,
                "reward": reward,  # Use the reward from env step
                "done": True,
                "info": filtered_info,
            }

        # Convert action to MiniWoB format
        miniwob_action = self._convert_action(action)

        # Execute action - returns (obs, reward, terminated, truncated, info)
        obs, reward, terminated, truncated, info = self.env.step(miniwob_action)

        self.current_obs = obs
        self.last_reward = reward
        self.done = terminated or truncated

        # Get new screenshot
        screenshot_bytes = self._get_screenshot()
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size

        # Filter out non-JSON-serializable fields from info
        filtered_info = {}
        for key, value in info.items():
            if key not in ['dom_elements']:  # Skip DOM elements
                try:
                    json.dumps(value)  # Test if serializable
                    filtered_info[key] = value
                except (TypeError, ValueError):
                    pass  # Skip non-serializable values

        return {
            "instruction": obs.get('utterance', ''),
            "screenshot": screenshot_bytes,
            "screen_width": width,
            "screen_height": height,
            "reward": reward,
            "done": self.done,
            "info": filtered_info,
        }

    def _convert_action(self, action: Dict):
        """Convert our action format to MiniWoB action format.

        MiniWoB actions are dicts with:
        - action_type: int (index from ActionTypes enum)
        - coords: [x, y] for coordinate-based actions
        - text: str for typing actions
        - key: str for key press actions
        - ref: int for element-based actions
        """
        import numpy as np
        from miniwob.action import ActionTypes

        action_type = action.get("type")

        if action_type == "click":
            x, y = action.get("x", 0), action.get("y", 0)
            # Native MiniWoB uses pixel coordinates directly!
            print(f"Click at coords: ({x}, {y})")

            # Draw visual indicator at exact click position
            # DISABLED: Green circles confuse the vision model
            # self._draw_click_indicator(x, y)

            return {
                "action_type": 2,  # CLICK_COORDS
                "coords": np.array([x, y], dtype=np.float32),
            }

        elif action_type == "type":
            text = action.get("text", "")
            return {
                "action_type": 10,  # TYPE_TEXT
                "text": text,
            }

        elif action_type == "key":
            keys = action.get("keys", [])
            if keys:
                return {
                    "action_type": 9,  # PRESS_KEY
                    "key": keys[0],
                }

        # Default: no-op
        return {"action_type": 0}  # NONE

    def _get_screenshot(self) -> bytes:
        """Get screenshot as PNG bytes."""
        if self.current_obs is None:
            # Return blank image
            img = Image.new('RGB', (160, 210), color=(255, 255, 255))
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        # Get screenshot from observation
        screenshot_array = self.current_obs.get('screenshot')
        if screenshot_array is None:
            # Return blank image
            img = Image.new('RGB', (160, 210), color=(255, 255, 255))
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        # Convert to PIL Image
        if screenshot_array.dtype != np.uint8:
            screenshot_array = (screenshot_array * 255).astype(np.uint8)

        img = Image.fromarray(screenshot_array)

        # Convert to PNG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()

    def _draw_click_indicator(self, x: int, y: int):
        """Draw a visual indicator at the exact click coordinates.

        This helps debug coordinate accuracy by showing where we're actually clicking.
        """
        try:
            if hasattr(self.env, 'instance') and hasattr(self.env.instance, 'driver'):
                driver = self.env.instance.driver

                # Inject JavaScript to draw a circle at the exact coordinates
                # Use bright green so it's different from the purple Selenium indicator
                script = f"""
                (function() {{
                    var circle = document.createElement('div');
                    circle.style.position = 'absolute';
                    circle.style.left = '{x - 5}px';  // Center the 10px circle
                    circle.style.top = '{y - 5}px';
                    circle.style.width = '10px';
                    circle.style.height = '10px';
                    circle.style.borderRadius = '50%';
                    circle.style.backgroundColor = 'lime';
                    circle.style.border = '2px solid darkgreen';
                    circle.style.zIndex = '10000';
                    circle.style.pointerEvents = 'none';  // Don't interfere with clicks
                    circle.style.opacity = '0.8';

                    document.body.appendChild(circle);

                    // Fade out and remove after 1 second
                    setTimeout(function() {{
                        circle.style.transition = 'opacity 0.5s';
                        circle.style.opacity = '0';
                        setTimeout(function() {{
                            circle.remove();
                        }}, 500);
                    }}, 1000);
                }})();
                """

                driver.execute_script(script)
        except Exception as e:
            # Don't fail if indicator drawing fails
            pass

    def close(self):
        """Close the environment."""
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()
