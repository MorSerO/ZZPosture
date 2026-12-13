"""Experimental shoulder-line display rule for one FlashPose.predict result."""
import json
import math
import sys


def shoulder_check(result, max_halfwidth=10.0):
    if not math.isfinite(max_halfwidth) or max_halfwidth <= 0:
        raise ValueError("max_halfwidth must be positive")
    rows = [m for m in result.get("measures", []) if m.get("measure") == "shoulder_line"]
    if len(rows) != 1 or rows[0].get("unit") != "deg":
        return {"action": "check_input", "reason": "请核对肩线字段及角度单位"}
    row = rows[0]
    angle, width = row.get("value"), row.get("halfwidth95")
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (angle, width)) or width <= 0:
        return {"action": "retake", "reason": "缺少有效肩线或误差范围，请让双肩完整入镜后重拍"}
    if width > max_halfwidth:
        return {"action": "retake", "reason": "肩线范围较宽，请保持手机水平、让双肩清晰可见后重拍"}
    return {"action": "show_with_range", "value_deg": (angle+90) % 180-90,
            "halfwidth95_deg": width, "period_deg": 180}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig") as f:
        print(json.dumps(shoulder_check(json.load(f)), ensure_ascii=False))
