"""Remove geographic metadata without retaining removed values or image originals.

Run with the bundled document Python runtime. Defaults to a read-only audit;
--apply performs the user-requested in-place cleanup and saves a hash-only log.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import struct
import zipfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps
from lxml import etree
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/privacy"
REGION = re.compile(r"\b(?:Africa|America|Antarctica|Arctic|Asia|Atlantic|Australia|Europe|Indian|Pacific)/[A-Za-z_+.-]+(?:/[A-Za-z_+.-]+)?\b")
AWARE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?[+-]\d{2}:?\d{2}\b")
GEO_KEYS = {"client_timezone", "local_timezone", "timezone", "time_zone", "tzname", "geolocation", "geo_location", "gps", "gpslatitude", "gpslongitude", "gpsaltitude", "latitude", "longitude", "gps_latitude", "gps_longitude", "gps_lat", "gps_lon"}
KEY_RE = re.compile(r'"(?:' + '|'.join(GEO_KEYS) + r')"\s*:', re.I)
TEXT_EXT = {'.md','.txt','.json','.csv','.xml','.yaml','.yml','.toml','.ini','.cfg','.py','.ps1','.cmd','.bat','.html','.htm','.ipynb','.svg','.log'}
IMAGE_EXT = {'.jpg','.jpeg','.png','.webp','.tif','.tiff'}
EMAIL = re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
CONTACT_PHONE = re.compile(r'(?<!\d)(?:\+\d{1,3}[- ]?)?1[3-9]\d{9}(?!\d)')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc_text(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def safe_text(text):
    # Delete the entire date-header parenthesis rather than leave a misleading label.
    parens = re.compile(r'[（(][^\r\n()（）]*(?:' + REGION.pattern + r')[^\r\n()（）]*[）)]')
    text = parens.sub('', text)
    text = REGION.sub('[位置已移除]', text)
    text = AWARE.sub(lambda m: utc_text(m.group()), text)
    return text


def clean_object(obj):
    if isinstance(obj, dict):
        return {k: clean_object(v) for k, v in obj.items() if k.lower() not in GEO_KEYS}
    if isinstance(obj, list):
        return [clean_object(v) for v in obj]
    return safe_text(obj) if isinstance(obj, str) else obj


def clean_text_bytes(data, suffix):
    text = data.decode('utf-8-sig')
    if not (REGION.search(text) or AWARE.search(text) or (suffix == '.json' and KEY_RE.search(text))):
        return data
    if suffix == '.json':
        obj = json.loads(text)
        result = json.dumps(clean_object(obj), ensure_ascii=False, indent=2, allow_nan=False)
        if text.endswith('\n'):
            result += '\n'
    else:
        result = safe_text(text)
    if result == text:
        return data
    encoded = result.encode('utf-8')
    return (b'\xef\xbb\xbf' + encoded) if data.startswith(b'\xef\xbb\xbf') else encoded


def jpeg_parts(data):
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('not JPEG')
    parts = [(0xd8, data[:2])]
    pos = 2
    while pos < len(data):
        start = pos
        if data[pos] != 0xff:
            raise ValueError('unexpected JPEG marker boundary')
        while pos < len(data) and data[pos] == 0xff:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker in (0xda, 0xd9):
            parts.append((marker, data[start:]))
            break
        if marker == 0x01 or 0xd0 <= marker <= 0xd7:
            parts.append((marker, data[start:pos]))
            continue
        length = int.from_bytes(data[pos:pos+2], 'big')
        if length < 2 or pos + length > len(data):
            raise ValueError('invalid JPEG segment')
        parts.append((marker, data[start:pos+length]))
        pos += length
    return parts


def image_orientation(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.getexif().get(274)


def orientation_exif(value):
    exif = Image.Exif()
    exif[274] = value
    return exif.tobytes()


def clean_image(data):
    if data.startswith(b'\xff\xd8'):
        parts = jpeg_parts(data)
        if not any(m in (0xe1, 0xed, 0xfe) for m, _ in parts):
            return data, {}
        orient = image_orientation(data)
        retained = [(m, b) for m, b in parts if m not in (0xe1, 0xed, 0xfe)]
        result = retained[0][1]
        if orient is not None:
            exif = orientation_exif(orient)
            result += b'\xff\xe1' + (len(exif)+2).to_bytes(2, 'big') + exif
        result += b''.join(b for _, b in retained[1:])
        invariant = sha(b''.join(b for _, b in retained))
        again = [(m, b) for m, b in jpeg_parts(result) if m not in (0xe1, 0xed, 0xfe)]
        assert sha(b''.join(b for _, b in again)) == invariant
        assert image_orientation(result) == orient
        return result, {'compressed_image_sha256': invariant, 'orientation_preserved': True}
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        chunks = []
        p = 8
        while p < len(data):
            n = int.from_bytes(data[p:p+4], 'big')
            kind = data[p+4:p+8]
            chunks.append((kind, data[p:p+n+12]))
            p += n + 12
        if not any(k in {b'tEXt',b'zTXt',b'iTXt',b'eXIf'} for k, _ in chunks):
            return data, {}
        orient = image_orientation(data)
        kept = [(k, b) for k, b in chunks if k not in {b'tEXt',b'zTXt',b'iTXt',b'eXIf'}]
        if orient is not None:
            payload = orientation_exif(orient)[6:]
            kind = b'eXIf'
            entry = len(payload).to_bytes(4, 'big') + kind + payload + struct.pack('>I', zlib.crc32(kind+payload))
            kept.insert(1, (kind, entry))
        result = data[:8] + b''.join(b for _, b in kept)
        invariant = sha(b''.join(b for k, b in chunks if k == b'IDAT'))
        assert sha(b''.join(b for k, b in kept if k == b'IDAT')) == invariant
        assert image_orientation(result) == orient
        return result, {'compressed_image_sha256': invariant, 'orientation_preserved': True}
    return data, {}


def clean_docx(data, filename):
    source = zipfile.ZipFile(io.BytesIO(data))
    contents = {i.filename: source.read(i.filename) for i in source.infolist()}
    parser = etree.XMLParser(remove_blank_text=False)
    remove_media = {n for n in contents if n.startswith('docProps/thumbnail.')}
    removed_rids = set()
    contact_hits = 0
    for name, raw in list(contents.items()):
        if not (name.endswith('.xml') or name.endswith('.rels')):
            continue
        tree = etree.fromstring(raw, parser)
        changed = False
        if name.endswith('.rels'):
            for element in list(tree):
                target = element.get('Target', '')
                if remove_media and ('thumbnail' in element.get('Type', '')) and Path(target).name in {Path(x).name for x in remove_media}:
                    removed_rids.add(element.get('Id'))
                    tree.remove(element)
                    changed = True
        for element in list(tree.iter()):
            if element.text:
                value = safe_text(element.text)
                contact_hits += len(EMAIL.findall(value)) + len(CONTACT_PHONE.findall(value))
                value = EMAIL.sub('[已移除]', value)
                value = CONTACT_PHONE.sub('[已移除]', value)
                if value != element.text:
                    element.text = value
                    changed = True
            for attr, val in list(element.attrib.items()):
                value = safe_text(val)
                value = EMAIL.sub('[已移除]', value)
                value = CONTACT_PHONE.sub('[已移除]', value)
                if val != value:
                    element.set(attr, value)
                    changed = True
        # Contact details can span multiple runs, including inside table cells.
        if name.startswith('word/') and name.endswith('.xml'):
            for paragraph in tree.xpath('//*[local-name()="p"]'):
                nodes = paragraph.xpath('.//*[local-name()="t"]')
                for pattern in (EMAIL, CONTACT_PHONE):
                    full = ''.join(n.text or '' for n in nodes)
                    for match in reversed(list(pattern.finditer(full))):
                        cursor = 0
                        for node in nodes:
                            value = node.text or ''
                            lo, hi = max(0, match.start()-cursor), min(len(value), match.end()-cursor)
                            if lo < hi:
                                node.text = value[:lo] + ('[已移除]' if cursor <= match.start() < cursor+len(value) else '') + value[hi:]
                            cursor += len(value)
                        changed = True
                        contact_hits += 1
        if changed:
            contents[name] = etree.tostring(tree, encoding='UTF-8', xml_declaration=True, standalone=True)
    for name in remove_media:
        contents.pop(name, None)
    for name, raw in list(contents.items()):
        if name.startswith('word/media/'):
            contents[name] = clean_image(raw)[0]
    if all(contents.get(i.filename) == source.read(i.filename) for i in source.infolist()) and len(contents) == len(source.infolist()):
        return data, {}
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as dest:
        for info in source.infolist():
            if info.filename in contents:
                dest.writestr(info, contents[info.filename])
    return out.getvalue(), {'identifying_embedded_images_removed': len(remove_media), 'identifying_contact_fields_removed': contact_hits}


def clean_pdf(data):
    reader = PdfReader(io.BytesIO(data))
    meta = reader.metadata or {}
    if not any(k in meta for k in ['/CreationDate','/ModDate']) and not reader.trailer['/Root'].get('/Metadata'):
        return data, {}
    before = [p.get_contents().get_data() if p.get_contents() else b'' for p in reader.pages]
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    writer.metadata = None
    safe = {str(k): safe_text(str(v)) for k,v in meta.items() if k not in ['/CreationDate','/ModDate']}
    if safe:
        writer.add_metadata(safe)
    writer.root_object.pop(NameObject('/Metadata'), None)
    out = io.BytesIO()
    writer.write(out)
    result = out.getvalue()
    check = PdfReader(io.BytesIO(result))
    after = [p.get_contents().get_data() if p.get_contents() else b'' for p in check.pages]
    assert before == after
    return result, {'pages': len(before), 'page_content_streams_unchanged': True}


def records_for_json(obj, prefix=''):
    """A hash of data after excluding only the removable metadata."""
    return sha(json.dumps(clean_object(obj), sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--output', type=Path, help='New audit JSON path; existing apply logs are never overwritten')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report_path = args.output or OUT / ('cleanup_manifest.json' if args.apply else f'scan_{stamp}.json')
    report_path = report_path.resolve()
    if not report_path.is_relative_to(ROOT):
        raise ValueError('audit path must stay inside the project')
    if report_path.exists():
        raise FileExistsError('preserve the existing audit log; use a new --output path')
    paths = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in {'.git', '__pycache__'}]
        for name in files:
            p = Path(base) / name
            if OUT in p.parents or p == Path(__file__).resolve():
                continue
            paths.append(p)
    rows, errors = [], []
    counts = Counter()

    def process(path):
        suffix = path.suffix.lower()
        if suffix not in IMAGE_EXT | TEXT_EXT | {'.docx','.pdf'}:
            return None
        original = path.read_bytes()
        facts = {}
        if suffix in IMAGE_EXT:
            cleaned, facts = clean_image(original)
            category = 'image_metadata'
        elif suffix == '.docx':
            cleaned, facts = clean_docx(original, path.name)
            category = 'word_location'
        elif suffix == '.pdf':
            cleaned, facts = clean_pdf(original)
            category = 'pdf_metadata'
        else:
            category = 'text_metadata'
            try:
                cleaned = clean_text_bytes(original, suffix)
            except UnicodeDecodeError:
                return None
            if suffix == '.json' and cleaned != original:
                facts['non_geographic_data_unchanged'] = records_for_json(json.loads(original.decode('utf-8-sig'))) == records_for_json(json.loads(cleaned.decode('utf-8-sig')))
                assert facts['non_geographic_data_unchanged']
        if cleaned == original:
            return None
        if args.apply:
            temporary = path.with_name(path.name + '.privacy-tmp')
            temporary.write_bytes(cleaned)
            os.replace(temporary, path)
        return {'path': path.relative_to(ROOT).as_posix(), 'category': category,
                'before_sha256': sha(original), 'after_sha256': sha(cleaned),
                'bytes_before': len(original), 'bytes_after': len(cleaned), **facts}

    # Parallelize image I/O; metadata containers remain serial and deterministic.
    images = [p for p in paths if p.suffix.lower() in IMAGE_EXT]
    others = [p for p in paths if p.suffix.lower() not in IMAGE_EXT]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(process, p): p for p in images}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                row = future.result()
                if row:
                    rows.append(row)
                    counts[row['category']] += 1
            except Exception as exc:
                errors.append({'path': futures[future].relative_to(ROOT).as_posix(), 'error_type': type(exc).__name__})
            if i % 5000 == 0:
                print('images_checked', i, 'changed', len(rows), flush=True)
    for path in others:
        try:
            row = process(path)
            if row:
                rows.append(row)
                counts[row['category']] += 1
        except Exception as exc:
            errors.append({'path': path.relative_to(ROOT).as_posix(), 'error_type': type(exc).__name__})
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'applied': args.apply, 'generated_at': datetime.now(timezone.utc).isoformat().replace('+00:00','Z'),
              'images_scanned': len(images), 'files_scanned': len(paths), 'changed_by_category': dict(counts),
              'removed_values_retained': False, 'records': sorted(rows, key=lambda x: x['path']), 'errors': errors}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'applied':args.apply, 'changed':dict(counts),'errors':errors}, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
