"""
Utility functions for Qwen VL models.
"""

import math


def smart_resize(height: int, width: int, factor: int = 28, max_pixels: int = 16 * 28 * 28 * 4 * 12800) -> tuple:
    """
    Intelligently resize an image to fit within constraints while maintaining aspect ratio.

    Args:
        height: Original image height
        width: Original image width
        factor: Resize factor (dimensions must be divisible by this)
        max_pixels: Maximum number of pixels allowed

    Returns:
        Tuple of (resized_height, resized_width)
    """
    if max_pixels is None:
        return height, width

    # Calculate current pixels
    current_pixels = height * width

    # If already under limit, just round to factor
    if current_pixels <= max_pixels:
        resized_height = round(height / factor) * factor
        resized_width = round(width / factor) * factor
        return resized_height, resized_width

    # Calculate scale factor to fit within max_pixels
    scale = math.sqrt(max_pixels / current_pixels)

    # Apply scale and round to factor
    resized_height = round((height * scale) / factor) * factor
    resized_width = round((width * scale) / factor) * factor

    # Ensure at least one factor in each dimension
    resized_height = max(factor, resized_height)
    resized_width = max(factor, resized_width)

    return resized_height, resized_width
