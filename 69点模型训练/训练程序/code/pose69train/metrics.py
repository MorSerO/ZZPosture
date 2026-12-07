import csv,json
from pathlib import Path
import numpy as np
from .common import save
from .data import GROUPS

PARTS={**GROUPS,'public23':list(range(23)),'head5':list(range(5)),'shoulders':[5,6],'elbows':[7,8],
       'wrists':[9,10],'hips':[11,12],'knees':[13,14],'ankles':[15,16],'left_foot':[17,18,19],'right_foot':[20,21,22]}
def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Metrics:
    def __init__(self):self.errors=[];self.normal=[];self.masks=[];self.quality=[]
    def add(self,xy,truth,mask,bbox,quality=None):
        d=np.linalg.norm(np.asarray(xy,float)-np.asarray(truth,float),axis=-1)
        self.errors.append(d);self.normal.append(d/np.linalg.norm(np.asarray(bbox)[2:]));self.masks.append(np.asarray(mask,bool))
        self.quality.append(quality)
    def summary(self):
        if not self.errors:raise ValueError('No evaluation samples')
        d=np.stack(self.errors);r=np.stack(self.normal);m=np.stack(self.masks)
        def calc(indices):
            mask=m[:,indices];count=int(mask.sum())
            if not count:return {'points':0,'pck05_pct':None,'pck10_pct':None,'epe_px':None,'nme':None,'p95_error_px':None}
            a=d[:,indices][mask];b=r[:,indices][mask]
            return {'points':count,'pck05_pct':float((b<=.05).mean()*100),'pck10_pct':float((b<=.10).mean()*100),
                    'epe_px':float(a.mean()),'nme':float(b.mean()),'p95_error_px':float(np.percentile(a,95))}
        total=calc(list(range(69)))
        if not total['points']:raise ValueError('No reference points in evaluation role')
        return total,[{'part':name,**calc(ix)} for name,ix in PARTS.items()],[{'point_index':j,**calc([j])} for j in range(69)]
    def write(self,folder,extra=None):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);total,parts,joints=self.summary()
        save(folder/'summary.json',{**total,**(extra or {})});write_csv(folder/'per_part.csv',parts);write_csv(folder/'per_point.csv',joints)
        lines=['# 69点位置评测','',f"人体：{len(self.errors)}；有效参考点：{total['points']}。",'',
          '| 范围 | 有效点 | PCK.05 % | PCK.10 % | EPE px | NME |','| --- | ---: | ---: | ---: | ---: | ---: |']
        for row in parts:
            values=[str(row['points'])]+['未评测' if row[k] is None else f'{row[k]:.5f}' for k in ['pck05_pct','pck10_pct','epe_px','nme']]
            lines.append('| '+row['part']+' | '+' | '.join(values)+' |')
        lines+=['','PCK按原始未扩人体框对角线5%/10%定义；仅按参考掩码计分，低响应不删点。',
          '69点各数据源部分覆盖，全局微平均不与旧17/133点总分直接混排。raw峰值不是已校准正确概率。']
        (folder/'report.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
        return total
