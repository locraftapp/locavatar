"""Fit an uploaded portrait to an avatar size the engine accepts.

The engine wants both dimensions to be multiples of 32, and the live worker's cost is
set by the generated pixel count, so a size is chosen by its short side. Scaling by the
short side keeps the subject's framing; the long side then lands wherever the source
aspect puts it and has to be nudged onto the 32 grid. Cropping takes that nudge out of
the edges, which loses a sliver of the frame. Padding keeps every pixel and fills the
gap with a mirrored, blurred continuation of the edge, which reads as out-of-focus
background rather than a hard border.
"""

import io
import math

import av
import numpy as np

# Both dimensions must be multiples of this for the backbone's latent grid.
ALIGN = 32
# The backbone's attention grid holds this many latent tokens at 16x downsampling.
MAX_LATENT_TOKENS = 4096
LATENT_STRIDE = 16
# Short sides offered to the page. A size with scale 2 is upscaled by NanoVSR after
# generation; the others stream the generated frame directly.
SIZES = {
    "288x2": {"short": 288, "scale": 2},
    "384": {"short": 384, "scale": 1},
    "384x2": {"short": 384, "scale": 2},
    "480": {"short": 480, "scale": 1},
    "480x2": {"short": 480, "scale": 2},
    "512": {"short": 512, "scale": 1},
    "640": {"short": 640, "scale": 1},
    "768": {"short": 768, "scale": 1},
}
DEFAULT_SIZE = "480x2"
FIT_MODES = ("pad", "crop")


def align_down(value):
    return max(ALIGN, value // ALIGN * ALIGN)


def align_up(value):
    return max(ALIGN, math.ceil(value / ALIGN) * ALIGN)


def target_size(source_width, source_height, short_side, fit):
    """Size the output for a short side, putting the long side on the 32 grid.

    Returns (width, height). `crop` rounds the long side down so the result is a centre
    crop of the scaled image; `pad` rounds it up so the scaled image sits centred with a
    filled margin. Either way the short side is exactly `short_side`.
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Portrait has no pixels")
    portrait = source_height >= source_width
    long_side = (source_height if portrait else source_width) / (source_width if portrait else source_height)
    scaled_long = short_side * long_side
    rounded = align_down(round(scaled_long)) if fit == "crop" else align_up(round(scaled_long))
    width, height = (short_side, rounded) if portrait else (rounded, short_side)
    return clamp_to_grid(width, height, short_side)


def clamp_to_grid(width, height, short_side):
    """Trim the long side until the latent grid fits the backbone's token budget."""
    while (width // LATENT_STRIDE) * (height // LATENT_STRIDE) > MAX_LATENT_TOKENS:
        if width >= height:
            width -= ALIGN
        else:
            height -= ALIGN
        if min(width, height) < min(short_side, ALIGN):
            raise ValueError("Portrait cannot be fitted within the backbone grid at this size")
    return width, height


def mirrored_blur(canvas, image, left, top):
    """Fill the margin around a placed image with a mirrored, blurred edge."""
    height, width = canvas.shape[:2]
    inner_h, inner_w = image.shape[:2]
    # Reflect the image outward to cover the whole canvas, then blur only that filler.
    pad_top, pad_left = top, left
    pad_bottom, pad_right = height - inner_h - top, width - inner_w - left
    reflected = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), mode="reflect")
    canvas[:] = box_blur(reflected, radius=max(2, min(width, height) // 24))
    canvas[top:top + inner_h, left:left + inner_w] = image
    return canvas


def box_blur(image, radius):
    """Separable box blur over a float32 copy, via a summed-area table per axis."""
    blurred = image.astype(np.float32)
    for axis in (0, 1):
        length = blurred.shape[axis]
        span = min(radius, max(1, length // 2))
        padded = np.pad(blurred, [(span, span) if index == axis else (0, 0) for index in range(3)], mode="edge")
        cumulative = np.cumsum(padded, axis=axis)
        zeros = np.zeros_like(np.take(cumulative, [0], axis=axis))
        cumulative = np.concatenate([zeros, cumulative], axis=axis)
        upper = np.take(cumulative, range(2 * span + 1, length + 2 * span + 1), axis=axis)
        lower = np.take(cumulative, range(0, length), axis=axis)
        blurred = (upper - lower) / (2 * span + 1)
    return blurred.round().clip(0, 255).astype(np.uint8)


def fit_portrait(data, short_side, fit="pad"):
    """Decode an uploaded image and fit it to `short_side`, returning (png_bytes, width, height).

    Decoding goes through PyAV, which is already a dependency and refuses anything that is
    not a real image, so an upload never reaches a decoder we did not intend.
    """
    if fit not in FIT_MODES:
        raise ValueError(f"Unsupported fit mode {fit}")
    with av.open(io.BytesIO(data)) as container:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            raise ValueError("Upload is not an image")
        frame = next(container.decode(stream), None)
        if frame is None:
            raise ValueError("Upload has no decodable frame")
        source = frame.to_ndarray(format="rgb24")
    height, width = source.shape[:2]
    out_width, out_height = target_size(width, height, short_side, fit)

    # Scale so the short side lands exactly, letting the long side overshoot or fall short.
    ratio = max(out_width / width, out_height / height) if fit == "crop" else min(out_width / width, out_height / height)
    scaled_w, scaled_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    scaled = resize(source, scaled_w, scaled_h)

    if fit == "crop":
        left, top = (scaled_w - out_width) // 2, (scaled_h - out_height) // 2
        result = scaled[top:top + out_height, left:left + out_width]
    else:
        left, top = (out_width - scaled_w) // 2, (out_height - scaled_h) // 2
        if (scaled_w, scaled_h) == (out_width, out_height):
            result = scaled
        else:
            result = mirrored_blur(np.empty((out_height, out_width, 3), dtype=np.uint8), scaled, left, top)
    return encode_png(result), out_width, out_height


def resize(image, width, height):
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
    return frame.reformat(width=width, height=height, format="rgb24", interpolation="BICUBIC").to_ndarray(format="rgb24")


def encode_png(image):
    """Encode to PNG through a bare codec context: one packet is already a whole PNG file,
    and the image2 muxer cannot write to an in-memory buffer."""
    codec = av.CodecContext.create("png", "w")
    codec.width, codec.height, codec.pix_fmt = image.shape[1], image.shape[0], "rgb24"
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
    return b"".join(bytes(packet) for packet in (*codec.encode(frame), *codec.encode(None)))
