"""给 LLM 看的图。都是重新编码的像素，不带任何拍摄信息；不改画面内容，只缩小或截取放大。"""
from __future__ import annotations
import io
from PIL import Image, ImageDraw, ImageFont

from . import knowledge

SKELETON = [('C5', 'C6'), ('C5', 'C7'), ('C7', 'C9'), ('C6', 'C8'), ('C8', 'C10'), ('C5', 'C11'), ('C6', 'C12'), ('C11', 'C12'), ('C11', 'C13'), ('C13', 'C15'),
            ('C12', 'C14'), ('C14', 'C16'), ('C15', 'W19'), ('C15', 'W17'), ('C16', 'W22'), ('C16', 'W20'), ('C3', 'C5'), ('C4', 'C6')]
LEFT, RIGHT, CENTRE = (0, 150, 255), (255, 120, 0), (60, 200, 90)


def jpeg(image):
    buffer = io.BytesIO(); image.convert('RGB').save(buffer, 'JPEG', quality=90)
    return buffer.getvalue()


def shrink(image, long_side):
    k = long_side / max(image.size)
    return image if k >= 1 else image.resize((round(image.width * k), round(image.height * k)), Image.Resampling.LANCZOS)


def _color(pid):
    part = knowledge.part_of(pid)
    return CENTRE if pid[0] not in 'CW' or len(part['ids']) == 1 else (LEFT, RIGHT)[part['ids'].index(pid)]


def annotate(image, result, ids, offset=(0, 0), scale=1.0, circles=True, labels=True, skeleton=False):
    """在图上画点、95% 误差圈和编号。本人左侧为蓝色，右侧为橙色，其余为绿色。"""
    canvas = image.convert('RGB').copy(); pen = ImageDraw.Draw(canvas); pts = {q['id']: q for q in result['points']}
    at = lambda i: ((pts[i]['x'] - offset[0]) * scale, (pts[i]['y'] - offset[1]) * scale)
    dot = max(2.5, max(canvas.size) / 220); font = ImageFont.load_default(size=max(11, round(max(canvas.size) / 48)))
    if skeleton:
        for a, b in SKELETON:
            if a in ids and b in ids:
                pen.line([at(a), at(b)], fill=(255, 255, 255), width=max(1, round(dot / 2)))
    for i in ids:
        x, y = at(i); color = _color(i); r = pts[i]['radius95_px']
        if circles and r:
            pen.ellipse([x - r * scale, y - r * scale, x + r * scale, y + r * scale], outline=color, width=max(1, round(dot / 2)))
        pen.ellipse([x - dot, y - dot, x + dot, y + dot], fill=color, outline=(0, 0, 0))
        if labels:
            pen.text((x + dot + 2, y - dot - 2), i, fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return canvas


def region_box(image, result, ids, margin=0.6):
    """包住这些点和它们误差圈的方框，四周留出足够的上下文。"""
    pts = [q for q in result['points'] if q['id'] in ids]; body = max(result['box_xywh'][2:])
    x0 = min(q['x'] - (q['radius95_px'] or 0) for q in pts); x1 = max(q['x'] + (q['radius95_px'] or 0) for q in pts)
    y0 = min(q['y'] - (q['radius95_px'] or 0) for q in pts); y1 = max(q['y'] + (q['radius95_px'] or 0) for q in pts)
    side = max(x1 - x0, y1 - y0, body * 0.12) * (1 + margin); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(max(0, min(cx - side / 2, image.width - side))), int(max(0, min(cy - side / 2, image.height - side)))
    return left, top, int(min(image.width, max(left + side, left + 16))), int(min(image.height, max(top + side, top + 16)))


def region(image, result, ids, long_side):
    """返回 (原样放大图, 带点和误差圈的放大图)。"""
    box = region_box(image, result, ids); crop = image.crop(box); k = min(4.0, long_side / max(crop.size))
    crop = crop.resize((max(1, round(crop.width * k)), max(1, round(crop.height * k))), Image.Resampling.LANCZOS)
    return crop, annotate(crop, result, ids, offset=box[:2], scale=k), box
