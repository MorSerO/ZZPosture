"""A cache representation limit never changes valid decoded image pixels."""
import hashlib,io,sqlite3
from contextlib import closing
from pathlib import Path
from PIL import Image

class _CacheLimitReached(Exception):pass

def image_uri_key(uri):
    value=uri if uri.startswith(('http://','https://')) else str(Path(uri).resolve())
    return hashlib.sha256(value.encode()).hexdigest()

def load_image_bindings(root):
    path=Path(root)/'data/index.sqlite'
    if not path.exists():return {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=120)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='teacher_image_sources'").fetchone():return {}
        return dict(db.execute('SELECT uri_key,raw_sha256 FROM teacher_image_sources'))

def expected_image_sha(bindings,uri,expected):
    bound=bindings.get(image_uri_key(uri))
    if expected and bound and expected!=bound:raise ValueError('Image identity conflicts with imported teacher labels')
    return expected or bound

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
