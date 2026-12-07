"""Build the full local sample index once; existing labels are never cleared."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import configuration,exclusive,workspace,save
from pose69train.data import Index
def main():
    config=configuration(ROOT/'config.json')
    with exclusive(workspace(config,'locks/gpu.lock')):
        index=Index(config)
        try:
            if index.count_all():
                if index.count_all()!=379813 or not index.db.execute("SELECT 1 FROM metadata WHERE key='fingerprint'").fetchone():
                    raise RuntimeError('Index preparation is incomplete. Do not start labelling or overwrite its data; inspect the preparation log first.')
                print('Local index already exists; saved labels retained. Records:',index.count_all());return
            manifests=[workspace(config,'manifests',name) for name in ['coco_train.jsonl','openimages_person.jsonl','gpa_train.jsonl']]
            counts=index.build(manifests);assert sum(counts.values())==379813 and counts['train']==331506
            result={'date':'2026-11-14','state':'ready','people_by_role':counts,'dataset_fingerprint':index.fingerprint,'teacher_labels_started':False}
            save(workspace(config,'local_preparation.json'),result);print(json.dumps(result))
        finally:index.close()
if __name__=='__main__':main()
