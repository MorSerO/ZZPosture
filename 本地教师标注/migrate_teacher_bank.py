"""Archive old recipe rows and preserve compatible completed DWPose coordinates."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'))
from pose69train.common import configuration,workspace,exclusive
from pose69train.data import Index
from pose69train.teacher_protocol import ensure_bank
def main():
    config=configuration(ROOT/'config.json')
    with exclusive(workspace(config,'locks/gpu.lock')):
        index=Index(config)
        try:result=ensure_bank(index,config)
        finally:index.close()
    print('TEACHER BANK READY',json.dumps(result or {'already_current':True}),flush=True)
if __name__=='__main__':main()
