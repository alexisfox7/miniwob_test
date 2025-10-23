"""Coordinate conversion utilities."""

from typing import Tuple


class CoordinateConverter:
    """Handles coordinate conversion between model space and screen space."""

    def __init__(
        self,
        coordinate_type: str = "relative",
        screen_width: int = None,
        screen_height: int = None,
        processed_width: int = None,
        processed_height: int = None,
    ):
        """
        Initialize coordinate converter.

        Args:
            coordinate_type: "relative" (0-999) or "absolute" (pixels)
            screen_width: Actual screen width in pixels
            screen_height: Actual screen height in pixels
            processed_width: Processed image width (what model saw)
            processed_height: Processed image height (what model saw)
        """
        self.coordinate_type = coordinate_type
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.processed_width = processed_width
        self.processed_height = processed_height

    def convert(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert model coordinates to screen pixel coordinates.

        Args:
            x: X coordinate from model
            y: Y coordinate from model

        Returns:
            Tuple of (x_pixel, y_pixel) in screen space
        """
        if not (self.screen_width and self.screen_height):
            return int(x), int(y)

        if self.coordinate_type == "relative":
            # Model outputs coordinates in 0-999 range
            # Scale to actual screen dimensions
            # Use round() instead of int() to avoid leftward/upward bias
            x_screen = round((x / 999.0) * self.screen_width)
            y_screen = round((y / 999.0) * self.screen_height)
            return x_screen, y_screen
        else:
            # Model outputs coordinates in processed image pixels
            # Scale from processed image to actual screen
            # Use round() instead of int() to avoid leftward/upward bias
            if self.processed_width and self.processed_height:
                x_screen = round((x / self.processed_width) * self.screen_width)
                y_screen = round((y / self.processed_height) * self.screen_height)
                return x_screen, y_screen
            return round(x), round(y)

    def update_dimensions(
        self,
        screen_width: int = None,
        screen_height: int = None,
        processed_width: int = None,
        processed_height: int = None,
    ):
        """Update screen and processed image dimensions."""
        if screen_width is not None:
            self.screen_width = screen_width
        if screen_height is not None:
            self.screen_height = screen_height
        if processed_width is not None:
            self.processed_width = processed_width
        if processed_height is not None:
            self.processed_height = processed_height
