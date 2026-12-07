"""A cache representation limit never changes valid decoded image pixels."""
import io
from PIL import Image

class _CacheLimitReached(Exception):pass

class _BoundedPNG(io.BytesIO):
    def __init__(self,limit):super().__init__();self.limit=int(limit)
    def write(self,data):
        if self.tell()+len(data)>self.limit:raise _CacheLimitReached()
        return super().write(data)

def decode_rgb(raw):
    Image.MAX_IMAGE_PIXELS=64*1024*1024
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        if int(source.getexif().get(274,1))!=1:raise ValueError('Normalize image orientation and labels before training')
        image=source.convert('RGB');image.info.clear();return image

def cache_png(image,limit,compress_level=6):
    """Return a lossless PNG or None if caching would exceed the item limit."""
    with _BoundedPNG(limit) as output:
        try:image.save(output,format='PNG',compress_level=compress_level)
        except _CacheLimitReached:return None
        return output.getvalue()
