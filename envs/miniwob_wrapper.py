"""
MiniWoB++ Environment Wrapper.
Provides a simplified interface to MiniWoB++ tasks with screenshot-based observations.
"""

import io
from typing import Dict, Tuple
import gymnasium as gym
import numpy as np
from PIL import Image


class MiniWoBEnvWrapper:
    """Wrapper for MiniWoB++ environment that provides screenshot and instruction interface."""

    def __init__(self, task_id: str, seed: int = 0, render_size: Tuple[int, int] = (1024, 768)):
        """
        Initialize MiniWoB++ environment wrapper.

        Args:
            task_id: The MiniWoB++ task identifier (e.g., "click-button-v1")
            seed: Random seed for reproducibility
            render_size: (width, height) of the rendered screenshot
        """
        self.task_id = task_id
        self.seed = seed
        self.render_size = render_size

        # Initialize the MiniWoB++ environment
        # Using the browsergym or miniwob environment
        try:
            # Try browsergym-miniwob first
            import browsergym.miniwob

            # MINIWOB_URL should be set in .env file
            env_name = f"browsergym/miniwob.{task_id}"
            self.env = gym.make(env_name, headless=True)
        except ImportError:
            # Fall back to direct miniwob++
            try:
                import miniwob
                from miniwob import MiniWoBEnvironment
                miniwob.configure(driver="selenium")
                self.env = MiniWoBEnvironment(task_id, seed=seed, width=render_size[0], height=render_size[1])
            except ImportError:
                raise ImportError(
                    "Neither browsergym-miniwob nor miniwob is installed. "
                    "Please install one of them:\n"
                    "  pip install browsergym-miniwob\n"
                    "or\n"
                    "  pip install miniwob"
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
                - info: dict, additional info
        """
        # Reset the environment
        obs, info = self.env.reset(seed=self.seed)

        # Store current observation
        self.current_obs = obs
        self.done = False
        self.last_reward = 0.0

        # Extract instruction from info
        instruction = self._extract_instruction(obs, info)

        # Get screenshot (now that current_obs is set)
        screenshot_bytes = self._get_screenshot()

        return {
            "instruction": instruction,
            "screenshot": screenshot_bytes,
            "info": info,
        }

    def step(self, action: Dict) -> Dict:
        """
        Execute an action in the environment.

        Args:
            action: Dictionary with keys:
                - type: str, action type ("click", "type", "scroll", "key", "wait", "terminate")
                - Additional fields depending on action type

        Returns:
            Dictionary containing observation, reward, done, info
        """
        # Convert our action format to the environment's expected format
        env_action = self._convert_action(action)

        # Handle special actions
        if action.get("type") == "wait":
            # For wait, we just take a no-op action
            import time
            time.sleep(action.get("time", 0.5))
            # Return current state without stepping
            screenshot_bytes = self._get_screenshot()
            instruction = self._extract_instruction(self.current_obs, {})
            return {
                "instruction": instruction,
                "screenshot": screenshot_bytes,
                "reward": self.last_reward,
                "done": self.done,
                "info": {},
            }

        if action.get("type") == "terminate":
            # Mark episode as done
            self.done = True
            screenshot_bytes = self._get_screenshot()
            instruction = self._extract_instruction(self.current_obs, {})
            return {
                "instruction": instruction,
                "screenshot": screenshot_bytes,
                "reward": self.last_reward,
                "done": True,
                "info": {},
            }

        # Execute the action
        obs, reward, terminated, truncated, info = self.env.step(env_action)

        self.current_obs = obs
        self.last_reward = reward
        self.done = terminated or truncated

        # Get new screenshot
        screenshot_bytes = self._get_screenshot()

        # Extract instruction
        instruction = self._extract_instruction(obs, info)

        return {
            "instruction": instruction,
            "screenshot": screenshot_bytes,
            "reward": reward,
            "done": self.done,
            "info": info,
        }

    def _convert_action(self, action: Dict):
        """Convert our action format to environment's format."""
        action_type = action.get("type")

        # BrowserGym uses string actions
        if action_type == "click":
            x, y = action.get("x", 0), action.get("y", 0)
            # BrowserGym expects: "click('x', 'y')" or "click(x, y)"
            return f"click({x}, {y})"

        elif action_type == "type":
            text = action.get("text", "")
            # BrowserGym expects send_keys for typing text
            return f"send_keys('{text}')"

        elif action_type == "key":
            keys = action.get("keys", [])
            # BrowserGym expects: "press('key')"
            if keys:
                return f"press('{keys[0]}')"

        elif action_type == "scroll":
            dy = action.get("dy", 0)
            return f"scroll({dy})"

        # Default to no-op
        return "noop()"

    def _get_screenshot(self) -> bytes:
        """Get screenshot as PNG bytes."""
        try:
            # For browsergym, try to get screenshot directly from the browser page
            if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'page'):
                page = self.env.unwrapped.page
                if page is not None:
                    screenshot_bytes = page.screenshot()
                    return screenshot_bytes

            # For browsergym, screenshot is in the observation
            if self.current_obs is not None and isinstance(self.current_obs, dict):
                # Try to get screenshot from observation
                if "screenshot" in self.current_obs:
                    screenshot = self.current_obs["screenshot"]

                    if isinstance(screenshot, bytes):
                        return screenshot
                    elif isinstance(screenshot, Image.Image):
                        buffer = io.BytesIO()
                        screenshot.save(buffer, format="PNG")
                        return buffer.getvalue()
                    elif isinstance(screenshot, np.ndarray):
                        # Convert numpy array to PIL Image
                        if screenshot.dtype == np.uint8:
                            img = Image.fromarray(screenshot)
                        else:
                            # Normalize to 0-255 range
                            screenshot = (screenshot * 255).astype(np.uint8)
                            img = Image.fromarray(screenshot)
                        buffer = io.BytesIO()
                        img.save(buffer, format="PNG")
                        return buffer.getvalue()

            # Try standard render method (will likely fail for browsergym)
            screenshot = self.env.render()
            if screenshot is not None:
                # Convert to PIL Image if needed
                if isinstance(screenshot, np.ndarray):
                    img = Image.fromarray(screenshot)
                elif isinstance(screenshot, bytes):
                    return screenshot
                else:
                    img = screenshot

                # Convert to PNG bytes
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                return buffer.getvalue()

        except Exception as e:
            print(f"Warning: Could not get screenshot: {e}")

        # Return a blank image as fallback
        img = Image.new('RGB', self.render_size, color=(255, 255, 255))
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return buffer.getvalue()

    def _extract_instruction(self, obs, info: Dict) -> str:
        """Extract instruction text from observation or info."""
        # Try different sources for instruction
        if isinstance(obs, dict):
            if "instruction" in obs:
                return obs["instruction"]
            if "utterance" in obs:
                return obs["utterance"]
            if "goal" in obs:
                return obs["goal"]

        if "instruction" in info:
            return info["instruction"]
        if "utterance" in info:
            return info["utterance"]
        if "goal" in info:
            return info["goal"]

        # Default instruction
        return f"Complete the {self.task_id} task"

    def close(self):
        """Close the environment."""
        if hasattr(self, 'env') and self.env is not None:
            self.env.close()
