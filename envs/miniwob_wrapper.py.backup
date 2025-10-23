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

    def __init__(self, task_id: str, seed: int = 0, render_size: Tuple[int, int] = (1024, 768), headless: bool = False):
        """
        Initialize MiniWoB++ environment wrapper.

        Args:
            task_id: The MiniWoB++ task identifier (e.g., "click-button-v1")
            seed: Random seed for reproducibility
            render_size: (width, height) of the rendered screenshot
            headless: Whether to run browser in headless mode (default: False to show browser)
        """
        self.task_id = task_id
        self.seed = seed
        self.render_size = render_size
        self.headless = headless

        # Initialize the MiniWoB++ environment
        # Using the browsergym or miniwob environment
        try:
            # Try browsergym-miniwob first
            import browsergym.miniwob

            # MINIWOB_URL should be set in .env file
            env_name = f"browsergym/miniwob.{task_id}"
            self.env = gym.make(env_name, headless=headless)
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

        # Get screenshot bytes
        screenshot_bytes = self._get_screenshot()

        # Get dimensions from the actual screenshot bytes (not from obs array)
        # to ensure consistency between what we show the agent and what coordinates mean
        img = Image.open(io.BytesIO(screenshot_bytes))
        actual_width, actual_height = img.size

        return {
            "instruction": instruction,
            "screenshot": screenshot_bytes,
            "screen_width": actual_width,
            "screen_height": actual_height,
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
        # Handle special actions before converting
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

        # Convert our action format to the environment's expected format
        env_action = self._convert_action(action)
        print(f"Debug: Sending action to env: {env_action}")

        # Execute the action
        obs, reward, terminated, truncated, info = self.env.step(env_action)
        print(f"Debug: Got reward: {reward}, done: {terminated or truncated}")

        self.current_obs = obs
        self.last_reward = reward
        self.done = terminated or truncated

        # Get new screenshot
        screenshot_bytes = self._get_screenshot()

        # Extract instruction
        instruction = self._extract_instruction(obs, info)

        # Get dimensions from the actual screenshot bytes
        img = Image.open(io.BytesIO(screenshot_bytes))
        actual_width, actual_height = img.size

        return {
            "instruction": instruction,
            "screenshot": screenshot_bytes,
            "screen_width": actual_width,
            "screen_height": actual_height,
            "reward": reward,
            "done": self.done,
            "info": info,
        }

    def _convert_action(self, action: Dict):
        """
        Convert our action format to environment's format.

        BrowserGym supports coordinate-based actions directly!
        We need to scale from screenshot coordinates to viewport coordinates.
        """
        action_type = action.get("type")

        if action_type == "click":
            x, y = action.get("x", 0), action.get("y", 0)

            # MiniWoB uses JavaScript events, so we need bid-based clicks
            # mouse_click doesn't work because MiniWoB listens for JS events, not DOM events
            element_bid = self._find_element_at_coords(x, y)

            if element_bid is not None:
                print(f"Click: screenshot ({x}, {y}) -> bid={element_bid}")
                return f"click(\"{element_bid}\")"
            else:
                print(f"Warning: No clickable element found at ({x}, {y})")
                return "noop()"

        elif action_type == "type":
            text = action.get("text", "")
            escaped_text = text.replace("'", "\\'")
            return f"keyboard_type('{escaped_text}')"

        elif action_type == "key":
            keys = action.get("keys", [])
            if keys:
                return f"keyboard_press('{keys[0]}')"

        elif action_type == "scroll":
            dy = action.get("dy", 0)
            dx = action.get("dx", 0)
            return f"scroll({dx}, {dy})"

        # Default to no-op
        return "noop()"

    def _screenshot_to_viewport_coords(self, x: int, y: int) -> tuple:
        """
        Convert screenshot coordinates to viewport coordinates.

        Args:
            x, y: Coordinates in screenshot space

        Returns:
            (viewport_x, viewport_y): Coordinates in viewport space
        """
        try:
            if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'page'):
                page = self.env.unwrapped.page
                if page is None:
                    return x, y

                # Get viewport and screenshot sizes
                viewport = page.viewport_size
                viewport_width, viewport_height = viewport['width'], viewport['height']

                # Get screenshot size
                if self.current_obs and isinstance(self.current_obs, dict) and "screenshot" in self.current_obs:
                    screenshot = self.current_obs["screenshot"]
                    if hasattr(screenshot, 'shape'):
                        screenshot_height, screenshot_width = screenshot.shape[:2]
                    else:
                        screenshot_width, screenshot_height = viewport_width, viewport_height
                else:
                    screenshot_width, screenshot_height = viewport_width, viewport_height

                # Scale from screenshot to viewport
                scale_x = viewport_width / screenshot_width
                scale_y = viewport_height / screenshot_height

                viewport_x = x * scale_x
                viewport_y = y * scale_y

                return viewport_x, viewport_y

        except Exception as e:
            print(f"Error converting coordinates: {e}")
            return x, y

        return x, y

    def _find_element_at_coords(self, x: int, y: int):
        """
        Find the element bid at the given pixel coordinates.

        IMPORTANT: Coordinates are in screenshot space, but DOM bounding boxes
        are in viewport space. Must scale coordinates to match!

        Returns the bid of the element, or None if no element found.
        """
        try:
            if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'page'):
                page = self.env.unwrapped.page
                if page is None:
                    return None

                # Get viewport size and screenshot size to calculate scaling
                viewport = page.viewport_size
                viewport_width, viewport_height = viewport['width'], viewport['height']

                # Get screenshot size from current observation
                if self.current_obs and isinstance(self.current_obs, dict) and "screenshot" in self.current_obs:
                    screenshot = self.current_obs["screenshot"]
                    if hasattr(screenshot, 'shape'):
                        # numpy array
                        screenshot_height, screenshot_width = screenshot.shape[:2]
                    else:
                        # Fallback - no scaling
                        screenshot_width, screenshot_height = viewport_width, viewport_height
                else:
                    screenshot_width, screenshot_height = viewport_width, viewport_height

                # Scale click coordinates from screenshot space to viewport/DOM space
                scale_x = viewport_width / screenshot_width
                scale_y = viewport_height / screenshot_height

                dom_x = x * scale_x
                dom_y = y * scale_y

                print(f"Coordinate scaling: screenshot ({x}, {y}) -> DOM ({dom_x:.1f}, {dom_y:.1f}) (scale: {scale_x:.3f}, {scale_y:.3f})")

                # Get all elements with bid attribute
                elements = page.query_selector_all('[bid]')

                # Find the SMALLEST element whose bounding box contains the click point
                # (to get the most specific/innermost element, not a container)
                best_element = None
                best_area = float('inf')
                best_distance = float('inf')
                fallback_element = None
                fallback_distance = float('inf')

                for element in elements:
                    try:
                        box = element.bounding_box()
                        if box is None:
                            continue

                        # Check if DOM point is inside bounding box (box is in DOM coords)
                        if (box['x'] <= dom_x <= box['x'] + box['width'] and
                            box['y'] <= dom_y <= box['y'] + box['height']):
                            # Point is inside - prefer the smallest containing element
                            area = box['width'] * box['height']
                            if area < best_area:
                                best_area = area
                                best_element = element

                        # Also calculate distance to center for fallback
                        center_x = box['x'] + box['width'] / 2
                        center_y = box['y'] + box['height'] / 2
                        distance = ((dom_x - center_x) ** 2 + (dom_y - center_y) ** 2) ** 0.5

                        if distance < fallback_distance:
                            fallback_distance = distance
                            fallback_element = element

                    except Exception:
                        continue

                # Use the smallest containing element
                if best_element is not None:
                    bid = best_element.get_attribute('bid')
                    print(f"Found element at ({x}, {y}): bid={bid}, area={best_area:.0f}px²")
                    return bid

                # If no element contains the point, use the closest one
                if fallback_element is not None and fallback_distance < 100:  # Within 100px
                    bid = fallback_element.get_attribute('bid')
                    print(f"No element at ({x}, {y}), using nearest element (bid={bid}, distance={fallback_distance:.1f}px)")
                    return bid

                return None

        except Exception as e:
            print(f"Error finding element at ({x}, {y}): {e}")
            return None

    def _get_screenshot(self) -> bytes:
        """
        Get screenshot as PNG bytes.

        IMPORTANT: Use obs["screenshot"] if available, as that's the coordinate
        system the environment uses for clicks!
        """
        try:
            # For browsergym, screenshot is in the observation - USE THIS FIRST!
            # This is critical because the environment's click coordinates
            # are relative to obs["screenshot"], not page.screenshot()
            if self.current_obs is not None and isinstance(self.current_obs, dict):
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

            # Fallback: try to get screenshot directly from the browser page
            # (but this may have different dimensions than what env expects!)
            if hasattr(self.env, 'unwrapped') and hasattr(self.env.unwrapped, 'page'):
                page = self.env.unwrapped.page
                if page is not None:
                    screenshot_bytes = page.screenshot()
                    return screenshot_bytes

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
