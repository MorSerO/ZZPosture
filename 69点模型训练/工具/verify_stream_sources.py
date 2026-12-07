"""Read a few source bytes and retain no remote response metadata."""
import json,urllib.request
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def main():
    rows=[]
    for name,url in [
        ('coco_https','https://images.cocodataset.org/train2017/000000000009.jpg'),
        ('coco_bucket_https','https://s3.amazonaws.com/images.cocodataset.org/train2017/000000000009.jpg'),
        ('openimages_https','https://open-images-dataset.s3.amazonaws.com/train/f9e0434389a1d4dd.jpg')]:
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-15','Accept-Encoding':'identity'}),timeout=15) as response:
                raw=response.read(16);row={'source':name,'http':response.status,'bytes_read':len(raw),'jpeg_prefix':raw.startswith(b'\xff\xd8')}
        except Exception as error:row={'source':name,'state':'unavailable_in_this_probe','exception':type(error).__name__}
        rows.append(row);print(json.dumps(row),flush=True)
    target=BASE/'验收记录/trainer_delivery_2026-11-13/stream_sources.json'
    target.write_bytes((json.dumps({'date':'2026-11-13','checks':rows,'complete_source_availability_guaranteed':False},indent=2)+'\n').encode())
if __name__=='__main__':main()
