"""
Native MiniWoB++ Environment Wrapper.
Uses the native miniwob library which supports coordinate-based actions.
"""

import io
import json
from typing import Dict, Tuple
import numpy as np
from PIL import Image, ImageDraw
from miniwob.environment import MiniWoBEnvironment
from miniwob.action import ActionTypes


class MiniWoBWrapper:
    """Wrapper for native MiniWoB++ that provides screenshot and instruction interface."""

    def __init__(self, task_id: str, seed: int = 0, headless: bool = False, visual_indicators: bool = False):
        """
        Initialize native MiniWoB++ environment wrapper.

        Args:
            task_id: The MiniWoB++ task identifier (e.g., "click-button")
            seed: Random seed for reproducibility
            headless: Whether to run browser in headless mode
            visual_indicators: Whether to draw visual indicators (circles) at click locations
        """
        self.task_id = task_id
        self.seed = seed
        self.headless = headless
        self.visual_indicators = visual_indicators
        self.last_click_coords = None  # Store last click coordinates for visualization

        # base url
        import os
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        base_url = f"file://{project_root}/miniwob-plusplus/miniwob/html/miniwob/"

        # create env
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
        # reset env
        obs, info = self.env.reset(seed=self.seed)
        self.current_obs = obs
        self.done = False
        self.last_reward = 0.0

        # get instruction
        instruction = obs.get('utterance', '')

        # get screenshot
        screenshot_bytes = self._get_screenshot()

        # get dimensions
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size

        # filter info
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
        # handle special actions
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
            # send NONE action to check if task complete
            import time
            import numpy as np
            time.sleep(0.5)
            miniwob_action = {"action_type": 0}
            obs, reward, terminated, truncated, info = self.env.step(miniwob_action)

            self.current_obs = obs
            self.last_reward = reward
            self.done = True  # Force done even if env doesn't mark it

            screenshot_bytes = self._get_screenshot()
            img = Image.open(io.BytesIO(screenshot_bytes))
            width, height = img.size

            # filter info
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
                "reward": reward,
                "done": True,
                "info": filtered_info,
            }

        # Show visual indicator BEFORE executing action
        if self.visual_indicators and action.get("type") == "click":
            x, y = action.get("x", 0), action.get("y", 0)
            self._show_click_indicator_on_browser(int(x), int(y))

        # convert action
        miniwob_action = self._convert_action(action)

        # execute action
        obs, reward, terminated, truncated, info = self.env.step(miniwob_action)

        self.current_obs = obs
        self.last_reward = reward
        self.done = terminated or truncated

        # get screenshot
        screenshot_bytes = self._get_screenshot()
        img = Image.open(io.BytesIO(screenshot_bytes))
        width, height = img.size

        # filter info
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
            print(f"Click at coords: ({x}, {y})")

            # Store coordinates for visual indicator
            self.last_click_coords = (int(x), int(y))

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

        # default: no-op
        return {"action_type": 0}

    def _show_click_indicator_on_browser(self, x: int, y: int):
        """Draw a visual indicator on the browser window at the specified coordinates.

        Args:
            x: X coordinate
            y: Y coordinate
        """
        if not hasattr(self, 'env') or not hasattr(self.env, 'instance'):
            return

        try:
            # JavaScript to create a visual indicator overlay
            js_code = f"""
            (function() {{
                // Remove any existing indicator
                var existing = document.getElementById('agent-click-indicator');
                if (existing) {{
                    existing.remove();
                }}

                // Create new indicator
                var indicator = document.createElement('div');
                indicator.id = 'agent-click-indicator';
                indicator.style.position = 'absolute';
                indicator.style.left = '{x - 8}px';
                indicator.style.top = '{y - 8}px';
                indicator.style.width = '16px';
                indicator.style.height = '16px';
                indicator.style.borderRadius = '50%';
                indicator.style.backgroundColor = 'rgba(147, 51, 234, 0.6)';
                indicator.style.border = '2px solid white';
                indicator.style.pointerEvents = 'none';
                indicator.style.zIndex = '999999';
                indicator.style.boxShadow = '0 0 10px rgba(147, 51, 234, 0.8)';

                // Add to task area
                var taskArea = document.getElementById('area') || document.body;
                taskArea.appendChild(indicator);

                // Fade out after 1 second
                setTimeout(function() {{
                    indicator.style.transition = 'opacity 0.5s';
                    indicator.style.opacity = '0';
                    setTimeout(function() {{
                        indicator.remove();
                    }}, 500);
                }}, 1000);
            }})();
            """

            # Execute JavaScript on the browser
            self.env.instance.driver.execute_script(js_code)

            # Small delay to ensure indicator is visible before click
            import time
            time.sleep(0.3)
        except Exception as e:
            # If JavaScript injection fails, silently continue
            pass

    def _draw_visual_indicator(self, img: Image.Image, x: int, y: int) -> Image.Image:
        """Draw a visual indicator (small circle) at the specified coordinates.

        IMPORTANT: This circle shows EXACTLY WHERE YOU CLICKED, not whether you succeeded!
        A small precise marker helps the agent understand click position accuracy.

        Args:
            img: PIL Image to draw on
            x: X coordinate
            y: Y coordinate

        Returns:
            Modified PIL Image with visual indicator
        """
        # Create a copy to avoid modifying the original
        img_copy = img.copy()
        draw = ImageDraw.Draw(img_copy)

        # Draw a small purple circle to show exact click point (not success indicator!)
        radius = 3  # Reduced from 8 to be more precise
        color = (147, 51, 234, 255)  # Purple, fully opaque
        outline_color = (255, 255, 255, 255)  # White outline

        # Draw white outline
        draw.ellipse(
            [(x - radius - 1, y - radius - 1), (x + radius + 1, y + radius + 1)],
            outline=outline_color,
            width=1
        )

        # Draw purple circle
        draw.ellipse(
            [(x - radius, y - radius), (x + radius, y + radius)],
            fill=color,
            outline=color
        )

        return img_copy

    def _get_screenshot(self) -> bytes:
        """Get screenshot as PNG bytes."""
        if self.current_obs is None:
            # blank image
            img = Image.new('RGB', (160, 210), color=(255, 255, 255))
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        # get screenshot
        screenshot_array = self.current_obs.get('screenshot')
        if screenshot_array is None:
            # blank image
            img = Image.new('RGB', (160, 210), color=(255, 255, 255))
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        # Convert to PIL Image
        if screenshot_array.dtype != np.uint8:
            screenshot_array = (screenshot_array * 255).astype(np.uint8)

        img = Image.fromarray(screenshot_array)

        # Add visual indicator if enabled and we have click coordinates
        if self.visual_indicators and self.last_click_coords is not None:
            x, y = self.last_click_coords
            img = self._draw_visual_indicator(img, x, y)

        # Convert to PNG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()


    def close(self):
        """Close the environment."""
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()
