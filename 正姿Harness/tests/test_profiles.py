"""Local archive and API tests, with synthetic photos and previously computed measurements."""
import io
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

from PIL import Image
from starlette.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from posture_harness import config
from posture_harness.desktop.core import Desktop
from posture_harness.desktop.profiles import Profiles
from posture_harness.desktop.server import create_app


def sample(name='a.jpg', value=4, color='#397786'):
    image = Image.new('RGB', (360, 480), color)
    image.info['exif'] = b'TEST-EXIF'
    points = [{'id':f'C{j}', 'name':str(j), 'x':120+100*(j%2), 'y':80+40*(j//2),
               'radius95_px':3, 'probability_within_tolerance':.9} for j in range(17)]
    row = dict(measure='shoulder_line',name='肩线倾角',value=value,unit='°',status='descriptive',
               text=f'{value}°',direction='本人左侧较低',range95=2.1,range80=1.4,range50=.8)
    return SimpleNamespace(key='photo1',image=image,scene=dict(view='front',posture='standing',mirrored=False,
                           camera='level',facing='camera'), box=[50,30,260,420], people=[], quality={},hint={},
                           about=None, conflict=None,path=Path(name), rejected={},checkup=[],
                           measured={'shoulder_line':row},result={'points':points,'measures':[dict(row)]})


class ProfilesTest(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cfg=deepcopy(config.DEFAULTS)
        cfg['runs']=folder.name
        self.desk=Desktop(cfg, engine=SimpleNamespace())
        self.addCleanup(self.desk.close)
        self.desk.measured['m1']={'photo':sample()}
        self.desk.warm=lambda: None
        app=create_app(self.desk,'profile-test',8765,mcp=False)
        self.client=TestClient(app,base_url='http://localhost:8765',headers={'X-Token':'profile-test'})
        self.addCleanup(self.client.close)
        self.root='/api/profiles'
        self.user=self.create('一号')
        self.url=f'{self.root}/{self.user}'
        self.records=self.url+'/records'
        self.body=dict(date='2025-01-22',note='自然站立',owner='m1',photo='photo1')

    def create(self,name):
        return self.client.post(self.root,json=dict(name=name,goal='肩颈')).json()['id']

    def save(self,**changes):
        response=self.client.post(self.records,json=self.body | changes)
        self.assertEqual(response.status_code,200,response.text)
        return response.json()['id']

    def test_auth_and_input(self):
        self.assertEqual(self.client.get(self.root,headers={'X-Token':'wrong'}).status_code,401)
        for name in ('  ', 'a'*41, '一号'):
            self.assertEqual(self.client.post(self.root,json={'name':name}).status_code,400)
        for change in [dict(date='2025-02-29'),dict(date='2999-01-01'),dict(photo='photo2'),
                       dict(note='x'*241),dict(owner='../bad')]:
            self.assertEqual(self.client.post(self.records,json=self.body|change).status_code,400)
        self.assertEqual(self.client.get(self.records).json()['records'],[])

    def test_new_profile_and_capture_are_atomic(self):
        url = self.root + '/new/records'
        body = self.body | {'name': '内联档案'}
        self.assertEqual(self.client.post(url, json=body | {'owner':'absent'}).status_code,400)
        self.assertEqual(len(self.client.get(self.root).json()['profiles']),1)
        result = self.client.post(url,json=body).json()
        records = self.client.get(self.root+'/'+result['profile']+'/records').json()['records']
        self.assertEqual(records[0]['id'],result['id'])

    def test_same_input_duplicate_and_restart(self):
        first=self.save()
        self.assertEqual(self.save(),first)
        self.desk.measured.clear()
        saved=Profiles(self.desk)
        self.assertEqual(saved.list_profiles()[0]['count'],1)
        row=self.client.get(self.records+'/'+first).json()
        self.assertEqual(row['measures'][0]['range95'],2.1)
        self.assertEqual(row['points'][0]['id'],'C0')
        self.assertNotIn('api_key_env',str(row))
        img=self.client.get(self.records+'/'+first+'/image')
        self.assertEqual(img.headers['cache-control'],'no-store')
        self.assertEqual(Image.open(io.BytesIO(img.content)).size,(360,480))
        self.assertNotIn(b'TEST-EXIF',img.content)

    def test_duplicate_submissions_are_atomic(self):
        def store(_):
            return Profiles(self.desk).visits('POST',self.user,None,self.body)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(store,range(8)))
        self.assertEqual(len({r['id'] for r in results}),1)
        self.assertEqual(sum(not r['duplicate'] for r in results),1)

    def test_access_is_scoped_and_deletion_cascades(self):
        visit=self.save()
        other=self.create('二号')
        wrong=f'{self.root}/{other}/records/{visit}'
        for method in ['GET','PUT','DELETE']:
            self.assertEqual(self.client.request(method,wrong,json=self.body).status_code,400)
        self.assertEqual(self.client.get(wrong+'/image').status_code,400)
        self.assertEqual(self.client.delete(self.url).status_code,200)
        self.assertEqual(self.client.get(self.records+'/'+visit).status_code,400)
        self.assertEqual(self.client.get(self.root).json()['profiles'][0]['id'],other)

    def test_metadata_and_chronological_order(self):
        first=self.save()
        self.desk.measured['m2']={'photo':sample('b.jpg', 2, '#a74d42')}
        second=self.save(owner='m2',date='2025-01-20')
        self.assertEqual(self.client.put(self.url,json={'name':'新名称','goal':'体态'}).status_code,200)
        records=lambda: self.client.get(self.records).json()['records']
        self.assertEqual([r['id'] for r in records()],[second,first])
        self.client.put(self.records+'/'+first,json={'date':'2025-01-10','note':'基准'})
        self.assertEqual(records()[0]['note'],'基准')
        self.assertEqual(self.client.delete(self.records+'/'+first).status_code,200)
        self.assertEqual([r['id'] for r in records()],[second])

    def test_live_session_requires_report(self):
        session=SimpleNamespace(photos={'photo1':sample()}, report=None)
        self.desk.live['run-a']=session
        self.assertEqual(self.client.post(self.records,json=self.body|{'owner':'run-a'}).status_code,400)
        session.report='completed'
        visit=self.save(owner='run-a')
        self.assertEqual(self.client.get(self.records+'/'+visit).json()['source'],'run-a')
