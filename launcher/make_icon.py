"""Generate multi-size PNG-encoded ICO icon for VoiceStudio."""
from __future__ import annotations

import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)

SIZES = (16, 32, 48, 256)


def render_icon(size: int) -> bytes:
    """Render a crisp rounded-square dark-indigo icon with white mic & waveform."""
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    # Work in normalized 256x256 vector space for consistent sharpness at all sizes
    scale = size / 256.0
    p.scale(scale, scale)

    # Rounded square background with dark indigo -> bright blue gradient
    margin = 10.0
    rect = QRectF(margin, margin, 256.0 - 2 * margin, 256.0 - 2 * margin)
    radius = 54.0

    grad = QLinearGradient(QPointF(0.0, 0.0), QPointF(256.0, 256.0))
    grad.setColorAt(0.0, QColor("#1e293b"))
    grad.setColorAt(0.55, QColor("#1d4ed8"))
    grad.setColorAt(1.0, QColor("#3b82f6"))

    bg_path = QPainterPath()
    bg_path.addRoundedRect(rect, radius, radius)
    p.fillPath(bg_path, grad)

    # Subtle inner border highlight
    border_pen = QPen(QColor(255, 255, 255, 42), 4.0)
    p.setPen(border_pen)
    p.drawPath(bg_path)

    # Crisp white microphone (center-left) + audio waveform bars (right & left)
    white = QColor("#ffffff")
    soft_white = QColor(255, 255, 255, 215)

    # Microphone capsule (centered horizontally at x=128)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(white)
    capsule = QRectF(104.0, 52.0, 48.0, 82.0)
    p.drawRoundedRect(capsule, 24.0, 24.0)

    # Microphone U-cradle arc + stand
    stroke_w = 14.0 if size >= 32 else 18.0
    mic_pen = QPen(white, stroke_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    p.setPen(mic_pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    arc_rect = QRectF(84.0, 74.0, 88.0, 84.0)
    # Qt angles are in 1/16th of a degree; 180 deg -> 360 deg (bottom half)
    p.drawArc(arc_rect, 180 * 16, 180 * 16)

    # Vertical stem & horizontal base
    p.drawLine(QPointF(128.0, 158.0), QPointF(128.0, 192.0))
    p.drawLine(QPointF(98.0, 192.0), QPointF(158.0, 192.0))

    # Symmetrical audio waveform bars flanking the microphone
    bar_w = 14.0 if size >= 32 else 18.0
    bar_pen = QPen(soft_white, bar_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    p.setPen(bar_pen)
    # Left waveform bars
    p.drawLine(QPointF(54.0, 96.0), QPointF(54.0, 144.0))
    p.drawLine(QPointF(34.0, 110.0), QPointF(34.0, 130.0))
    # Right waveform bars
    p.drawLine(QPointF(202.0, 96.0), QPointF(202.0, 144.0))
    p.drawLine(QPointF(222.0, 110.0), QPointF(222.0, 130.0))

    p.end()

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = img.save(buf, "PNG")
    if not ok:
        raise RuntimeError(f"Failed to encode {size}x{size} icon as PNG")
    return bytes(buf.data())


def write_ico(out_path: Path, sizes: tuple[int, ...] = SIZES) -> None:
    """Write a standard ICO file containing PNG-encoded frames."""
    frames = [(sz, render_icon(sz)) for sz in sizes]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ICONDIR header: reserved=0, type=1 (ICO), count=len(frames)
    header = struct.pack("<HHH", 0, 1, len(frames))
    entries = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(frames)

    for sz, png_bytes in frames:
        w = 0 if sz >= 256 else sz
        h = 0 if sz >= 256 else sz
        entries += struct.pack(
            "<BBBBHHII",
            w,
            h,
            0,  # color count
            0,  # reserved
            1,  # color planes
            32,  # bits per pixel
            len(png_bytes),
            offset,
        )
        payload += png_bytes
        offset += len(png_bytes)

    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def main() -> None:
    app = QGuiApplication.instance() or QGuiApplication(["make_icon"])
    _ = app
    out_path = Path(__file__).resolve().parent / "voicestudio.ico"
    write_ico(out_path)
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
