"""
React Website Environment Wrapper.
Provides a screenshot + instruction interface for arbitrary React websites,
compatible with coordinate-based agents.
"""

import io
import json
import logging
import time
import yaml
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.wait import WebDriverWait
from selenium.common.exceptions import TimeoutException, NoSuchElementException


logger = logging.getLogger(__name__)


class ReactWebsiteWrapper:
    """Wrapper for arbitrary React websites that provides screenshot and instruction interface."""

    def __init__(self, task_path: str = None, task_config: Dict = None):
        """
        Initialize React website environment wrapper.

        Args:
            task_path: Path to YAML task definition file
            task_config: Task configuration dict (alternative to task_path)
        """
        if task_path and not task_config:
            with open(task_path, 'r') as f:
                task_config = yaml.safe_load(f)
        elif not task_config:
            raise ValueError("Either task_path or task_config must be provided")

        self.task_config = task_config
        self.task_id = task_config.get('task_id', 'unknown')
        self.url = task_config['url']
        self.screen_width, self.screen_height = task_config.get('screen_size', [1280, 800])
        self.instruction = task_config['instruction']
        self.success_config = task_config.get('success_conditions', {})
        self.reset_strategy = task_config.get('reset_strategy', 'navigate_to_url')
        self.reset_config = task_config.get('reset_config', {})
        self.headless = task_config.get('headless', False)
        self.visual_indicators = task_config.get('visual_indicators', False)

        # State tracking
        self.driver = None
        self.episode_start_time = None
        self.last_click_coords = None
        self.done = False
        self.last_reward = 0.0
        self.episode_count = 0
        self.device_pixel_ratio = 1.0  # Will be detected after browser starts

        # Initialize browser
        self._init_browser()

    def _init_browser(self):
        """Initialize Chrome browser with Selenium."""
        options = webdriver.ChromeOptions()

        if self.headless:
            options.add_argument('--headless=new')

        # Set window size
        options.add_argument(f'--window-size={self.screen_width},{self.screen_height}')

        # Additional options for stability
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--disable-blink-features=AutomationControlled')

        # Create driver
        self.driver = webdriver.Chrome(options=options)

        # Set window size explicitly (in case argument didn't work)
        self.driver.set_window_size(self.screen_width, self.screen_height)

        # Verify actual window size
        actual_size = self.driver.get_window_size()
        logger.info(f"Initialized Chrome browser - requested: {self.screen_width}x{self.screen_height}, actual: {actual_size['width']}x{actual_size['height']}")

        # Detect device pixel ratio (e.g., 2.0 for Retina displays)
        # We need to navigate somewhere first to execute JavaScript
        self.driver.get("about:blank")
        self.device_pixel_ratio = self.driver.execute_script("return window.devicePixelRatio;")
        logger.info(f"Detected device pixel ratio: {self.device_pixel_ratio}")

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
        self.episode_count += 1
        self.done = False
        self.last_reward = 0.0
        self.last_click_coords = None
        self.episode_start_time = time.time()

        logger.info(f"Resetting environment (episode {self.episode_count}, strategy: {self.reset_strategy})")

        # Execute reset strategy
        if self.reset_strategy == 'navigate_to_url':
            self._reset_navigate()
        elif self.reset_strategy == 'clear_state':
            self._reset_clear_state()
        elif self.reset_strategy == 'restart_browser':
            self._reset_restart_browser()
        else:
            logger.warning(f"Unknown reset strategy '{self.reset_strategy}', using navigate_to_url")
            self._reset_navigate()

        # Wait for page to be ready
        self._wait_for_page_ready()

        # Get initial screenshot
        screenshot_bytes = self._get_screenshot()

        # Get actual screenshot dimensions (may differ from requested due to DPI scaling)
        img = Image.open(io.BytesIO(screenshot_bytes))
        actual_width, actual_height = img.size
        logger.info(f"Screenshot dimensions: requested={self.screen_width}x{self.screen_height}, actual={actual_width}x{actual_height}")

        return {
            "instruction": self.instruction,
            "screenshot": screenshot_bytes,
            "screen_width": actual_width,  # Use actual screenshot dimensions
            "screen_height": actual_height,
            "info": {
                "task_id": self.task_id,
                "url": self.url,
                "episode": self.episode_count,
            },
        }

    def _reset_navigate(self):
        """Reset by navigating to the start URL."""
        try:
            self.driver.get(self.url)
        except Exception as e:
            logger.error(f"Failed to navigate to {self.url}: {e}")
            raise

    def _reset_clear_state(self):
        """Reset by clearing browser state and navigating to start URL."""
        try:
            # Clear cookies, localStorage, sessionStorage
            self.driver.delete_all_cookies()
            self.driver.execute_script("""
                localStorage.clear();
                sessionStorage.clear();
            """)
            # Navigate to URL
            self.driver.get(self.url)
        except Exception as e:
            logger.error(f"Failed to clear state and navigate: {e}")
            raise

    def _reset_restart_browser(self):
        """Reset by restarting the entire browser."""
        try:
            self.driver.quit()
            self._init_browser()
            self.driver.get(self.url)
        except Exception as e:
            logger.error(f"Failed to restart browser: {e}")
            raise

    def _wait_for_page_ready(self):
        """Wait for the page to be fully loaded and ready."""
        wait_after_reset = self.reset_config.get('wait_after_reset', 1.0)
        ready_element = self.reset_config.get('ready_element')
        ready_timeout = self.reset_config.get('ready_timeout', 10.0)

        # Wait for document ready state
        try:
            WebDriverWait(self.driver, ready_timeout).until(
                lambda d: d.execute_script('return document.readyState') == 'complete'
            )
        except TimeoutException:
            logger.warning("Timeout waiting for document.readyState === 'complete'")

        # Wait for specific element if specified
        if ready_element:
            try:
                WebDriverWait(self.driver, ready_timeout).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, ready_element))
                )
                logger.debug(f"Ready element '{ready_element}' found")
            except TimeoutException:
                logger.warning(f"Timeout waiting for ready element '{ready_element}'")

        # Additional wait time
        if wait_after_reset > 0:
            time.sleep(wait_after_reset)

        logger.debug("Page ready")

    def step(self, action: Dict) -> Dict:
        """
        Execute an action in the environment.

        Args:
            action: Dictionary with keys:
                - type: str, action type ("click", "type", "key", "scroll", "drag", "wait", "terminate")
                - Additional fields depending on action type

        Returns:
            Dictionary containing observation, reward, done, info
        """
        # Handle special actions
        if action.get("type") == "wait":
            wait_time = action.get("time", 0.5)
            logger.debug(f"Waiting {wait_time}s")
            time.sleep(wait_time)
            return self._create_observation()

        if action.get("type") == "terminate":
            logger.info("Agent terminated episode")
            time.sleep(0.5)  # Brief delay before checking success
            done, reward, reason = self._check_success()
            self.done = True
            self.last_reward = reward
            logger.info(f"Episode terminated: done={done}, reward={reward}, reason={reason}")

            obs = self._create_observation()
            obs['done'] = True
            obs['reward'] = reward
            obs['info']['termination_reason'] = reason
            return obs

        # Execute action
        try:
            self._execute_action(action)
        except Exception as e:
            logger.error(f"Failed to execute action {action}: {e}")
            # Continue anyway to allow agent to recover

        # Small delay after action
        time.sleep(0.1)

        # Check success conditions
        done, reward, reason = self._check_success()
        self.done = done
        self.last_reward = reward

        if done:
            logger.info(f"Episode ended: reward={reward}, reason={reason}")

        # Create observation
        obs = self._create_observation()
        obs['done'] = done
        obs['reward'] = reward
        obs['info']['success_reason'] = reason

        return obs

    def _execute_action(self, action: Dict):
        """Execute a single action on the browser."""
        action_type = action.get("type")

        if action_type == "click":
            x, y = action.get("x", 0), action.get("y", 0)
            logger.info(f"Click at device pixels ({x}, {y}) - visual_indicators={self.visual_indicators}")

            # Convert from device pixels to CSS pixels
            # Agent coordinates are in device pixels (screenshot space)
            # JavaScript elementFromPoint uses CSS pixels
            css_x = x / self.device_pixel_ratio
            css_y = y / self.device_pixel_ratio
            logger.info(f"Converted to CSS pixels: ({css_x}, {css_y}) [DPR={self.device_pixel_ratio}]")

            # Store coordinates for visual indicator (in device pixels)
            self.last_click_coords = (int(x), int(y))

            # Show visual indicator before click (using CSS pixels for positioning)
            if self.visual_indicators:
                logger.info(f"Showing visual indicator at CSS ({css_x}, {css_y})")
                self._show_click_indicator_on_browser(int(css_x), int(css_y))
            else:
                logger.warning("Visual indicators are disabled in task config")

            # Execute click using JavaScript with CSS pixels
            self.driver.execute_script(f"""
                var element = document.elementFromPoint({css_x}, {css_y});
                if (element) {{
                    element.click();
                }} else {{
                    console.log('No element found at ({css_x}, {css_y})');
                }}
            """)

        elif action_type == "type":
            text = action.get("text", "")
            logger.debug(f"Type text: '{text}'")

            from selenium.webdriver.common.action_chains import ActionChains
            actions = ActionChains(self.driver)
            actions.send_keys(text)
            actions.perform()

        elif action_type == "key":
            keys = action.get("keys", [])
            if keys:
                logger.debug(f"Press keys: {keys}")

                from selenium.webdriver.common.action_chains import ActionChains
                from selenium.webdriver.common.keys import Keys

                # Map key names to Selenium Keys
                key_mapping = {
                    "enter": Keys.ENTER,
                    "return": Keys.RETURN,
                    "tab": Keys.TAB,
                    "backspace": Keys.BACKSPACE,
                    "delete": Keys.DELETE,
                    "space": Keys.SPACE,
                    "up": Keys.ARROW_UP,
                    "down": Keys.ARROW_DOWN,
                    "left": Keys.ARROW_LEFT,
                    "right": Keys.ARROW_RIGHT,
                    "escape": Keys.ESCAPE,
                    "esc": Keys.ESCAPE,
                }

                actions = ActionChains(self.driver)
                for key in keys:
                    selenium_key = key_mapping.get(key.lower(), key)
                    actions.send_keys(selenium_key)
                actions.perform()

        elif action_type == "scroll":
            x = action.get("x", self.screen_width // 2)
            y = action.get("y", self.screen_height // 2)
            dy = action.get("dy", 0)
            logger.debug(f"Scroll at ({x}, {y}) by dy={dy}")

            # Scroll using JavaScript
            # Negative dy = scroll down, positive dy = scroll up
            self.driver.execute_script(f"""
                var element = document.elementFromPoint({x}, {y});
                if (element) {{
                    element.scrollBy(0, {-dy});
                }}
            """)

        elif action_type == "drag":
            from_x = action.get("from_x", 0)
            from_y = action.get("from_y", 0)
            to_x = action.get("to_x", 0)
            to_y = action.get("to_y", 0)
            logger.debug(f"Drag from ({from_x}, {from_y}) to ({to_x}, {to_y})")

            from selenium.webdriver.common.action_chains import ActionChains

            # Find element at start position
            element = self.driver.execute_script(f"""
                return document.elementFromPoint({from_x}, {from_y});
            """)

            if element:
                # Calculate offset from element position
                element_rect = self.driver.execute_script("""
                    var rect = arguments[0].getBoundingClientRect();
                    return {{x: rect.left, y: rect.top}};
                """, element)

                offset_x = to_x - element_rect['x']
                offset_y = to_y - element_rect['y']

                actions = ActionChains(self.driver)
                actions.click_and_hold(element)
                actions.move_by_offset(offset_x, offset_y)
                actions.release()
                actions.perform()

        else:
            logger.warning(f"Unknown action type: {action_type}")

    def _check_success(self) -> Tuple[bool, float, str]:
        """
        Check if the task has been completed successfully.

        Returns:
            Tuple of (done, reward, reason)
        """
        success_type = self.success_config.get('type', 'timeout')
        success_value = self.success_config.get('value')
        timeout_seconds = self.success_config.get('timeout_seconds', 30)

        # Check timeout
        elapsed_time = time.time() - self.episode_start_time
        if elapsed_time >= timeout_seconds:
            return True, -1.0, f"Timeout after {timeout_seconds}s"

        # Check success condition
        try:
            if success_type == 'url_contains':
                current_url = self.driver.current_url
                if success_value and success_value in current_url:
                    return True, 1.0, f"URL contains '{success_value}'"

            elif success_type == 'url_equals':
                current_url = self.driver.current_url
                if success_value and current_url == success_value:
                    return True, 1.0, f"URL equals '{success_value}'"

            elif success_type == 'element_exists':
                if success_value:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, success_value)
                    if elements:
                        return True, 1.0, f"Element '{success_value}' exists"

            elif success_type == 'element_not_exists':
                if success_value:
                    elements = self.driver.find_elements(By.CSS_SELECTOR, success_value)
                    if not elements:
                        return True, 1.0, f"Element '{success_value}' does not exist"

            elif success_type == 'manual':
                # Manual labeling - never auto-complete
                pass

            elif success_type == 'timeout':
                # Only timeout-based completion
                pass

        except Exception as e:
            logger.error(f"Error checking success condition: {e}")

        # Not done yet
        return False, 0.0, "In progress"

    def _show_click_indicator_on_browser(self, x: int, y: int):
        """Draw a visual indicator on the browser window at the specified coordinates."""
        logger.info(f"_show_click_indicator_on_browser called with x={x}, y={y}")
        try:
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
                indicator.style.position = 'fixed';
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

                document.body.appendChild(indicator);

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

            self.driver.execute_script(js_code)
            logger.info("Visual indicator JavaScript executed successfully")
            time.sleep(0.3)  # Brief delay to ensure indicator is visible
            logger.info("Finished showing visual indicator")

        except Exception as e:
            logger.error(f"Failed to show click indicator: {e}", exc_info=True)

    def _get_screenshot(self) -> bytes:
        """Get screenshot as PNG bytes."""
        try:
            # Get screenshot from Selenium
            screenshot_png = self.driver.get_screenshot_as_png()

            # Convert to PIL Image
            img = Image.open(io.BytesIO(screenshot_png))

            # Add visual indicator if enabled and we have click coordinates
            if self.visual_indicators and self.last_click_coords is not None:
                x, y = self.last_click_coords
                img = self._draw_visual_indicator(img, x, y)

            # Convert back to PNG bytes
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

        except Exception as e:
            logger.error(f"Failed to capture screenshot: {e}")
            # Return blank image
            img = Image.new('RGB', (self.screen_width, self.screen_height), color=(255, 255, 255))
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()

    def _draw_visual_indicator(self, img: Image.Image, x: int, y: int) -> Image.Image:
        """Draw a visual indicator (small circle) at the specified coordinates."""
        img_copy = img.copy()
        draw = ImageDraw.Draw(img_copy)

        # Draw a small purple circle to show exact click point
        radius = 3
        color = (147, 51, 234, 255)  # Purple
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

    def _create_observation(self) -> Dict:
        """Create observation dictionary."""
        screenshot_bytes = self._get_screenshot()

        # Get actual screenshot dimensions (may differ from requested due to DPI scaling)
        img = Image.open(io.BytesIO(screenshot_bytes))
        actual_width, actual_height = img.size

        return {
            "instruction": self.instruction,
            "screenshot": screenshot_bytes,
            "screen_width": actual_width,  # Use actual screenshot dimensions
            "screen_height": actual_height,
            "reward": self.last_reward,
            "done": self.done,
            "info": {
                "task_id": self.task_id,
                "url": self.driver.current_url if self.driver else self.url,
                "episode": self.episode_count,
                "elapsed_time": time.time() - self.episode_start_time if self.episode_start_time else 0,
            },
        }

    def close(self):
        """Close the environment and browser."""
        if self.driver:
            try:
                self.driver.quit()
                logger.info("Browser closed")
            except Exception as e:
                logger.error(f"Error closing browser: {e}")
