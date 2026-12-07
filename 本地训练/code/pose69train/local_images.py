"""Direct local-disk mirror resolution for remote COCO and Open Images assets."""
from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import urlsplit

from .common import ROOT, read
from .image_cache import image_uri_key

COCO_PATH = re.compile(r'^/images\.cocodataset\.org/train2017/(\d{12}\.jpg)$')
COCO_ALT_PATH = re.compile(r'^/train2017/(\d{12}\.jpg)$')
OI_PATH = re.compile(r'^/train/([0-9a-f]{16}\.jpg)$')
OI_ALT_PATH = re.compile(r'^/open-images-dataset/train/([0-9a-f]{16}\.jpg)$')


def local_image_relpath(uri: str, key: str | None = None) -> Path:
    """Deterministic sharded relative path for a remote image URI."""
    uri_key = key or image_uri_key(uri)
    parts = urlsplit(uri)
    if parts.scheme in ('http', 'https') and not parts.query and not parts.fragment:
        host = (parts.hostname or '').lower()
        if host == 's3.amazonaws.com':
            match = COCO_PATH.fullmatch(parts.path)
            if match:
                return Path('coco2017') / uri_key[:2] / match.group(1)
            match = OI_ALT_PATH.fullmatch(parts.path)
            if match:
                name = match.group(1)
                return Path('openimages') / name[:2] / name
        elif host == 'images.cocodataset.org':
            match = COCO_ALT_PATH.fullmatch(parts.path)
            if match:
                return Path('coco2017') / uri_key[:2] / match.group(1)
        elif host == 'open-images-dataset.s3.amazonaws.com':
            match = OI_PATH.fullmatch(parts.path)
            if match:
                name = match.group(1)
                return Path('openimages') / name[:2] / name
    return Path('by_key') / uri_key[:2] / (uri_key + '.img')


def local_image_path(root: Path, uri: str, key: str | None = None) -> Path:
    return Path(root) / local_image_relpath(uri, key)


def resolve_local_images(config: dict | None = None) -> tuple[Path | None, bool]:
    """Return (mirror_root, local_only) if a local image mirror directory is present."""
    cfg = config or {}
    configured = cfg.get('local_images_dir')
    if configured is False or configured == '':
        return None, False
    if configured:
        candidate = Path(configured)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        candidate = candidate.resolve()
    else:
        candidate = (ROOT / 'local_images').resolve()
    if not candidate.is_dir():
        if cfg.get('local_images_only'):
            raise FileNotFoundError('Configured local_images directory does not exist: ' + str(candidate))
        return None, False
    manifest_path = candidate / 'manifest.json'
    complete = False
    if manifest_path.is_file():
        try:
            complete = bool(read(manifest_path).get('complete'))
        except (ValueError, OSError):
            complete = False
    local_only = bool(cfg.get('local_images_only', complete))
    return candidate, local_only
