"""python example.py photo.jpg [x,y,w,h]   ->  prints confidence and posture measures, saves result.json and result.png"""
import json, sys
from pathlib import Path

from flash_pose import FlashPose, draw

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
box = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
model = FlashPose.from_pretrained(Path(__file__).resolve().parent)
result = model.predict(sys.argv[1], box)
for p in result['points'][:23]:
    print(f"{p['id']:>4} x={p['x']:7.1f} y={p['y']:7.1f}  P={p['probability_within_tolerance']:.2f}  95% radius={p['radius95_px']:.1f}px")
for m in result['measures']:
    if m['halfwidth95'] is not None:
        print(f"{m['measure']:<28}{m['value']:9.3f} +- {m['halfwidth95']:.3f} {m['unit']}")
Path('result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
draw(sys.argv[1], result, 'result.png')
print('Saved result.json and result.png')
