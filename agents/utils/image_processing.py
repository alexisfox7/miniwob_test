"""Image processing utilities for vision models."""

import base64
import math
from io import BytesIO
from PIL import Image


def round_to_factor(value: int, factor: int) -> int:
    """
    Round value to nearest multiple of factor.

    Args:
        value: Value to round
        factor: Factor to round to

    Returns:
        Rounded value
    """
    return max(factor, (value // factor) * factor)


def smart_resize(height: int, width: int, factor: int = 32, max_pixels: int = 16 * 16 * 4 * 12800) -> tuple:
    """
    Smart resize function for Qwen VL models.

    Resizes images while maintaining aspect ratio and ensuring dimensions are
    multiples of the factor, and total pixels don't exceed max_pixels.

    Args:
        height: Original image height
        width: Original image width
        factor: Factor to round dimensions to (default: 32)
        max_pixels: Maximum number of pixels allowed (default: 16*16*4*12800)

    Returns:
        Tuple of (resized_height, resized_width)
    """
    # Calculate current number of pixels
    current_pixels = height * width

    # If already within limits, just round to factor
    if current_pixels <= max_pixels:
        resized_height = round_to_factor(height, factor)
        resized_width = round_to_factor(width, factor)

        # Double-check we're still under max_pixels
        if resized_height * resized_width <= max_pixels:
            return resized_height, resized_width

    # Need to scale down
    scale = math.sqrt(max_pixels / current_pixels)

    # Apply scaling
    new_height = int(height * scale)
    new_width = int(width * scale)

    # Round to factor
    resized_height = round_to_factor(new_height, factor)
    resized_width = round_to_factor(new_width, factor)

    # Ensure we're under the limit
    while resized_height * resized_width > max_pixels:
        # Reduce the larger dimension
        if resized_height > resized_width:
            resized_height = max(factor, resized_height - factor)
        else:
            resized_width = max(factor, resized_width - factor)

    return resized_height, resized_width


def encode_image(image_content: bytes) -> str:
    """
    Encode image bytes to base64 string.

    Args:
        image_content: Raw image bytes

    Returns:
        Base64 encoded string
    """
    return base64.b64encode(image_content).decode("utf-8")


def process_image(image_bytes: bytes) -> str:
    """
    Process an image for Qwen VL models.
    For small images (like MiniWoB), don't resize to avoid aspect ratio distortion.

    Args:
        image_bytes: Raw image bytes (e.g., PNG screenshot)

    Returns:
        Base64 encoded processed image
    """
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size
    current_pixels = width * height
    max_pixels = 16 * 16 * 4 * 12800

    # Only resize if image is too large
    # For MiniWoB (typically ~500x300 = 150K pixels), no resize needed
    if current_pixels > max_pixels:
        resized_height, resized_width = smart_resize(
            height=height,
            width=width,
            factor=32,
            max_pixels=max_pixels,
        )
        image = image.resize((resized_width, resized_height))

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    processed_bytes = buffer.getvalue()

    return base64.b64encode(processed_bytes).decode("utf-8")
