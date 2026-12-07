"""Acquire a bounded official GPA cropped test subset without storing its archive."""
from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import json
import os
import re
import sqlite3
import struct
import sys
import tarfile
import time
import zlib
from pathlib import Path, PurePosixPath

import numpy as np
import requests
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parents[1]
FILE_IDS = {
    'annotations': '1HnWcM50WOTJQ5mg4cjsC_D0wS2PC0_xn',
    'cropped_images': '1_GZw5pSc2BlcEguyTxtt9RswgOykiFcj',
    'camera_ids': '1MhLNn0QeRTPegkPKi6EhUKrsN5BF7Pdb',
}
JOINT_NAMES = ('pelv,spin,spi1,spi2,spi3,neck,head,htop,rcla,rsho,relb,rwri,rhan,rfin,'
               'rthu,rthu2,lcla,lsho,lelb,lwri,lhan,lfin,lthu,lthu2,rhip,rkne,rank,rfoo,'
               'rtoe,lhip,lkne,lank,lfoo,ltoe').split(',')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def folder_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())


class StreamSource(io.RawIOBase):
    """Count and hash returned bytes; reconnect by a checked HTTP byte range."""
    def __init__(self, session, file_id, label, checkpoint=None):
        self.session, self.file_id, self.label = session, file_id, label
        self.response = None
        self.count = 0
        self.sha = hashlib.sha256()
        self.expected = None
        self.retry_count = 0
        self.started = time.perf_counter()
        self.last_notice = self.started
        self.checkpoint = checkpoint
        self._connect()

    def readable(self):
        return True

    def _connect(self):
        headers = {'Accept-Encoding': 'identity'}
        if self.count:
            headers['Range'] = f'bytes={self.count}-'
        response = self.session.get(
            'https://drive.usercontent.google.com/download',
            params={'id': self.file_id, 'export': 'download', 'confirm': 't'},
            headers=headers, stream=True, timeout=(20, 45))
        response.raise_for_status()
        if 'text/html' in response.headers.get('Content-Type', '').lower():
            response.close()
            raise RuntimeError(f'{self.label}: source returned an HTML page instead of data')
        if self.count:
            content_range = response.headers.get('Content-Range', '')
            if response.status_code != 206 or not content_range.startswith(f'bytes {self.count}-'):
                response.close()
                raise RuntimeError(f'{self.label}: source did not honor byte-range resume')
        elif response.headers.get('Content-Length'):
            self.expected = int(response.headers['Content-Length'])
        self.response = response

    def read(self, size=-1):
        if size < 0:
            raise ValueError('unbounded reads are disabled')
        if not size:
            return b''
        for _ in range(5):
            try:
                data = self.response.raw.read(size, decode_content=False)
                if not data and self.expected is not None and self.count < self.expected:
                    raise OSError('source ended before the declared length')
                self.count += len(data)
                self.sha.update(data)
                now = time.perf_counter()
                if now-self.last_notice >= 15:
                    print(f'{self.label}: received {self.count/1048576:.1f} MiB, elapsed {now-self.started:.1f} s', flush=True)
                    self.last_notice = now
                    if self.checkpoint:
                        self.checkpoint()
                return data
            except (requests.RequestException, OSError, Exception) as exc:
                # Response.raw uses urllib3 exceptions, not always RequestException.
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                self.retry_count += 1
                self.response.close()
                if self.retry_count > 4:
                    raise RuntimeError(f'{self.label}: read retries exhausted') from exc
                print(f'{self.label}: reconnecting after {type(exc).__name__}', flush=True)
                time.sleep(min(self.retry_count, 3))
                self._connect()
        raise RuntimeError('unreachable read retry state')

    def readinto(self, buffer):
        value = self.read(len(buffer))
        buffer[:len(value)] = value
        return len(value)

    def close(self):
        if self.response is not None:
            self.response.close()
        super().close()


class JSONObjects:
    """Incrementally decode object items from top-level JSON arrays."""
    def __init__(self, source, chunk_size=1048576):
        self.source = source
        self.chunk_size = chunk_size
        self.buffer = ''
        self.pos = 0
        self.eof = False
        self.utf8 = codecs.getincrementaldecoder('utf-8')()
        self.decoder = json.JSONDecoder()

    def fill(self):
        self.buffer = self.buffer[self.pos:]
        self.pos = 0
        chunk = self.source.read(self.chunk_size)
        self.eof = not chunk
        self.buffer += self.utf8.decode(chunk, final=self.eof)
        if len(self.buffer) > 16*1048576:
            raise ValueError('single JSON value exceeds the bounded parsing buffer')

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos].isspace():
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ''
            self.fill()

    def expect(self, char):
        if self.peek() != char:
            raise ValueError(f'expected JSON delimiter {char}')
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                item, self.pos = self.decoder.raw_decode(self.buffer, self.pos)
                return item
            except json.JSONDecodeError:
                if self.eof:
                    raise
                self.fill()

    def items(self):
        self.expect('{')
        while self.peek() != '}':
            key = self.value()
            self.expect(':')
            if key in {'images', 'annotations'}:
                self.expect('[')
                index = 0
                while self.peek() != ']':
                    item = self.value()
                    if not isinstance(item, dict):
                        raise ValueError('expected object record')
                    yield key, index, item
                    index += 1
                    if self.peek() == ',':
                        self.pos += 1
                    elif self.peek() != ']':
                        raise ValueError('invalid JSON array boundary')
                self.expect(']')
            else:
                self.value()
            if self.peek() == ',':
                self.pos += 1
            elif self.peek() != '}':
                raise ValueError('invalid JSON object boundary')
        self.expect('}')
        if self.peek():
            raise ValueError('unexpected trailing JSON content')


def open_index(path):
    conn = sqlite3.connect(path)
    conn.execute('PRAGMA journal_mode=OFF')
    conn.execute('PRAGMA synchronous=OFF')
    conn.execute('PRAGMA temp_store=MEMORY')
    conn.execute('PRAGMA cache_size=-16384')
    conn.execute('PRAGMA max_page_count=131072')
    conn.execute('CREATE TABLE IF NOT EXISTS images (id INTEGER PRIMARY KEY, stem TEXT NOT NULL UNIQUE)')
    conn.execute('CREATE TABLE IF NOT EXISTS test (stem TEXT PRIMARY KEY, image_id INTEGER, camera TEXT, payload TEXT)')
    return conn


def prepare_index(out, session, cameras, budget, state):
    index = out/'_work/index.sqlite'
    checkpoint = out/'_work/metadata_receipt.json'
    if checkpoint.exists():
        receipt = json.loads(checkpoint.read_text(encoding='utf-8'))
        if receipt.get('state') == 'complete' and index.exists():
            return open_index(index), receipt
    conn = open_index(index)
    if conn.execute('SELECT COUNT(*) FROM images').fetchone()[0]:
        raise RuntimeError('incomplete metadata index exists; retain the attempt and use a new subset ID')
    seen_images = seen_annotations = test_count = 0

    def update():
        state.update(phase='metadata', images_indexed=seen_images, annotations_scanned=seen_annotations, test_records_indexed=test_count)
        write_json(out/'status.json', state)

    with StreamSource(session, FILE_IDS['annotations'], 'annotations', update) as source:
        for key, _, item in JSONObjects(source).items():
            if key == 'images':
                stem = PurePosixPath(item['file_name']).stem
                if not re.fullmatch(r'\d{10}', stem):
                    raise ValueError('unexpected image basename')
                conn.execute('INSERT INTO images VALUES (?,?)', (int(item['id']), stem))
                seen_images += 1
            else:
                seen_annotations += 1
                if item.get('istests') not in (True,1) or item.get('istrains') not in (False,0):
                    continue
                image_id = int(item['image_id'])
                row = conn.execute('SELECT stem FROM images WHERE id=?', (image_id,)).fetchone()
                if row is None:
                    raise ValueError('annotation has no matching image record')
                stem = row[0]
                if int(stem) >= len(cameras):
                    raise ValueError('image ID exceeds camera mapping')
                camera = str(cameras[int(stem)])
                conn.execute('INSERT INTO test VALUES (?,?,?,?)', (stem, image_id, camera, json.dumps(item,separators=(',',':'))))
                test_count += 1
            if (seen_images+seen_annotations) % 4000 == 0:
                conn.commit()
                if folder_bytes(out) > budget-128*1048576:
                    raise RuntimeError('metadata index approaches the storage cap; stopping before image acquisition')
        conn.commit()
        if source.expected is not None and source.count != source.expected:
            raise ValueError('annotation response was not read completely')
        receipt = {'state':'complete','date':state['date'],'source_file_id':FILE_IDS['annotations'],
                   'source_filename':'xyz_gpa12_mdp_cntind_crop_cam_c2g.json','bytes_received':source.count,
                   'source_sha256':source.sha.hexdigest(),'source_saved_as_complete_file':False,
                   'image_records':seen_images,'annotation_records':seen_annotations,'test_records':test_count,
                   'read_retries':source.retry_count}
    write_json(checkpoint, receipt)
    update()
    return conn, receipt


def quotas(counts, target):
    result = {camera:0 for camera in sorted(counts)}
    while sum(result.values()) < target:
        advanced = False
        for camera in result:
            if result[camera] < counts[camera] and sum(result.values()) < target:
                result[camera] += 1
                advanced = True
        if not advanced:
            raise ValueError('insufficient official test records')
    return result


def validate_geometry(annotation):
    xyz = np.asarray(annotation['joint_cams'], dtype=np.float64)
    if xyz.shape != (3,34):
        raise ValueError('unexpected 3D reference shape')
    xyz = xyz.T
    xy = np.asarray(annotation['joint_imgs'], dtype=np.float64)
    focal = np.asarray(annotation['c_f'], dtype=np.float64)
    center = np.asarray(annotation['c_c'], dtype=np.float64)
    if xy.shape != (34,2) or focal.shape != (2,) or center.shape != (2,):
        raise ValueError('unexpected 2D reference or camera shape')
    if not np.isfinite(xyz).all() or not np.isfinite(xy).all() or (xyz[:,2] <= 0).any() or (focal <= 0).any():
        raise ValueError('invalid reference coordinates')
    projected = xyz[:,:2]/xyz[:,2:3]*focal+center
    error = float(np.linalg.norm(projected-xy,axis=1).max())
    if error > 0.1:
        raise ValueError('cropped camera and reference projection disagree')
    return xyz, xy, focal, center, error


def metadata_cleaner():
    def clean_png(data):
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('expected source PNG')
        chunks=[]
        pos=8
        while pos<len(data):
            length=int.from_bytes(data[pos:pos+4],'big')
            kind=data[pos+4:pos+8]
            chunks.append((kind,data[pos:pos+length+12]))
            pos+=length+12
        removed={b'tEXt',b'zTXt',b'iTXt',b'eXIf'}
        if not any(kind in removed for kind,_ in chunks):
            return data,{}
        with Image.open(io.BytesIO(data)) as image:
            orientation=image.getexif().get(274)
        kept=[(kind,block) for kind,block in chunks if kind not in removed]
        if orientation is not None:
            exif=Image.Exif();exif[274]=orientation;payload=exif.tobytes()[6:]
            kind=b'eXIf'
            block=len(payload).to_bytes(4,'big')+kind+payload+struct.pack('>I',zlib.crc32(kind+payload))
            kept.insert(1,(kind,block))
        result=data[:8]+b''.join(block for _,block in kept)
        assert digest(b''.join(block for kind,block in chunks if kind==b'IDAT'))==digest(b''.join(block for kind,block in kept if kind==b'IDAT'))
        with Image.open(io.BytesIO(result)) as image:
            assert image.getexif().get(274)==orientation
        return result,{}
    return clean_png


def acquire_images(out, session, conn, budget, target, state):
    cleaner = metadata_cleaner()
    counts = dict(conn.execute('SELECT camera, COUNT(*) FROM test GROUP BY camera'))
    desired = quotas(counts, target)
    selected_counts = {camera:0 for camera in desired}
    items = []
    manifest_path = out/'samples.jsonl'
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            data = (out/item['file_name']).read_bytes()
            if digest(data) != item['sha256']:
                raise ValueError('previously acquired image failed its hash check')
            items.append(item)
            selected_counts[item['camera_id']] += 1
    selected_stems = {Path(x['file_name']).stem for x in items}
    (out/'images').mkdir(exist_ok=True)
    existing_size = folder_bytes(out)
    skipped = {'non_test':0,'camera_quota_full':0,'already_acquired':0}
    seen_members = 0
    started = time.perf_counter()

    def update():
        state.update(phase='images', images_completed=len(items), camera_counts=selected_counts,
                     camera_targets=desired, stored_bytes=folder_bytes(out))
        write_json(out/'status.json', state)

    if len(items) < target:
        with StreamSource(session, FILE_IDS['cropped_images'], 'cropped archive', update) as source:
            # Prefetch at most 1 MiB, independent of total archive size.
            with io.BufferedReader(source, buffer_size=1048576) as buffered:
                with tarfile.open(fileobj=buffered, mode='r|gz') as archive, manifest_path.open('a',encoding='utf-8') as manifest:
                    for member in archive:
                        seen_members += 1
                        if not member.isfile() or not member.name.lower().endswith('.png'):
                            continue
                        path = PurePosixPath(member.name)
                        if path.is_absolute() or '..' in path.parts or len(path.parts) != 2 or path.parts[0] != 'Gaussian_cropped_images':
                            raise ValueError('unexpected archive member path')
                        stem = path.stem
                        if not re.fullmatch(r'\d{10}', stem):
                            raise ValueError('unexpected archive image basename')
                        if stem in selected_stems:
                            skipped['already_acquired'] += 1
                            continue
                        row = conn.execute('SELECT image_id,camera,payload FROM test WHERE stem=?',(stem,)).fetchone()
                        if row is None:
                            skipped['non_test'] += 1
                            continue
                        image_id,camera,payload = row
                        if selected_counts[camera] >= desired[camera]:
                            skipped['camera_quota_full'] += 1
                            continue
                        if member.size > 16*1048576:
                            raise ValueError('individual image exceeds its size cap')
                        if existing_size+member.size+16*1048576 > budget:
                            raise RuntimeError('storage cap reached; subset remains incomplete')
                        annotation = json.loads(payload)
                        xyz,xy,focal,center,error = validate_geometry(annotation)
                        original = archive.extractfile(member).read()
                        if len(original) != member.size:
                            raise ValueError('incomplete archive member')
                        with Image.open(io.BytesIO(original)) as image:
                            image.verify()
                        clean, _ = cleaner(original)
                        with Image.open(io.BytesIO(clean)) as image:
                            width,height = image.size
                            image.load()
                            decoded_sha = digest(image.convert('RGB').tobytes())
                            if 34853 in image.getexif():
                                raise ValueError('unexpected image metadata after cleaning')
                        filename = f'images/{stem}.png'
                        dest = out/filename
                        if dest.exists():
                            raise FileExistsError('refusing to overwrite an unrecorded image')
                        dest.write_bytes(clean)
                        item = {'image_id':image_id,'annotation_id':int(annotation['id']),'file_name':filename,
                                'source_archive_member':member.name,'camera_id':camera,'width':width,'height':height,
                                'bytes':len(clean),'sha256':digest(clean),'source_member_sha256':digest(original),
                                'decoded_rgb_sha256':decoded_sha,'metadata_changed':clean!=original,
                                'max_reference_projection_error_pixels':error,'source_annotation':annotation,
                                'keypoints_2d':xy.tolist(),'keypoints_3d_camera':xyz.tolist(),
                                'camera_intrinsics':{'f':focal.tolist(),'c':center.tolist()},
                                'split':'official_test','source_variant':'official_cropped'}
                        manifest.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
                        manifest.flush()
                        items.append(item)
                        selected_stems.add(stem)
                        selected_counts[camera] += 1
                        existing_size += len(clean)+len(json.dumps(item).encode())+1
                        if len(items)%25==0:
                            update()
                            if folder_bytes(out)>budget:
                                raise RuntimeError('storage cap reached')
                            print(f'images saved {len(items)}/{target}; cameras {selected_counts}; stored {folder_bytes(out)/1048576:.1f} MiB',flush=True)
                        if len(items) == target:
                            break
                network = {'bytes_read':source.count,'source_file_id':FILE_IDS['cropped_images'],
                           'prefix_sha256':source.sha.hexdigest(),'whole_archive_read':source.count==source.expected,
                           'whole_archive_saved':False,'read_retries':source.retry_count}
    else:
        network = {'resume_used_existing_images':True,'whole_archive_saved':False}
    if len(items) != target:
        raise RuntimeError('archive ended before all required test images were found')
    return items, {'camera_targets':desired,'camera_counts':selected_counts,'members_visited':seen_members,
                   'skipped':skipped,'elapsed_seconds':time.perf_counter()-started,'network':network,
                   'method':'camera-stratified first valid official-test encounters in source archive order',
                   'globally_uniform_random_sample':False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--images',type=int,default=1000)
    parser.add_argument('--max-bytes',type=int,default=1000000000)
    parser.add_argument('--date',default='2026-11-08')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(EXPERIMENT.resolve()):
        raise ValueError('output must remain inside the experiment folder')
    out.mkdir(parents=True,exist_ok=True)
    (out/'_work').mkdir(exist_ok=True)
    state={'state':'running','date':args.date,'target_images':args.images,'images_completed':0,
           'storage_limit_bytes':args.max_bytes,'variant':'official_cropped','full_archive_saved':False}
    if (out/'annotations.json').exists():
        raise FileExistsError('completed annotation output already exists; do not overwrite an archived subset')
    write_json(out/'status.json',state)
    session = requests.Session()
    session.trust_env = False
    started = time.perf_counter()
    conn = None
    try:
        cameras = np.load(out/'_work/cam_ids_750k.npy',allow_pickle=False)
        conn,metadata_receipt = prepare_index(out,session,cameras,args.max_bytes,state)
        items,acquisition = acquire_images(out,session,conn,args.max_bytes,args.images,state)
        data={'dataset':'GPA','variant':'official_cropped','split':'official_test','joint_names':JOINT_NAMES,
              'coordinate_convention':{'keypoints_2d':'cropped image pixels','keypoints_3d_camera':'camera coordinates in source units; source protocol uses millimeters'},
              'sampling':acquisition,'images':[{k:v for k,v in item.items() if k!='source_annotation'} for item in items],
              'source_annotations':[item['source_annotation'] for item in items]}
        write_json(out/'annotations.json',data)
        write_json(out/'source_receipt.json',{'date':args.date,'annotation_source':metadata_receipt,'image_source':acquisition['network'],
                   'camera_source':json.loads((out/'_work/camera_source.json').read_text(encoding='utf-8')),
                   'upstream':'https://wangzheallen.github.io/GPA','license_reference':'https://wangzheallen.github.io/GPA',
                   'acquisition_code_sha256':digest(Path(__file__).read_bytes())})
        conn.close();conn=None
        # Only this run's regenerable full candidate index is discarded. Keep all
        # selected images, annotations, source receipts, and the acquired mapping.
        index=out/'_work/index.sqlite'
        write_json(out/'_work/index_receipt.json',{'bytes':index.stat().st_size,'sha256':file_digest(index),
                   'purpose':'temporary complete candidate lookup','removed_after_selection':True})
        if not index.resolve().is_relative_to(out/'_work'):
            raise ValueError('invalid temporary index boundary')
        index.unlink()
        if folder_bytes(out)>args.max_bytes:
            raise RuntimeError('final storage cap exceeded')
        state.update(state='complete',phase='complete',images_completed=len(items),stored_bytes=folder_bytes(out),
                     elapsed_seconds=time.perf_counter()-started,sampling=acquisition)
        write_json(out/'status.json',state)
        checksums={p.relative_to(out).as_posix():{'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
                   for p in out.rglob('*') if p.is_file() and p.name!='checksums.json'}
        write_json(out/'checksums.json',checksums)
        print(json.dumps({'state':'complete','images':len(items),'stored_bytes':folder_bytes(out),
                          'elapsed_seconds':time.perf_counter()-started},ensure_ascii=False),flush=True)
    except BaseException as exc:
        if conn is not None:
            conn.commit();conn.close()
        state.update(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                     error_type=type(exc).__name__,elapsed_seconds=time.perf_counter()-started,
                     stored_bytes=folder_bytes(out))
        write_json(out/'status.json',state)
        raise
    finally:
        session.close()


if __name__=='__main__':
    main()
