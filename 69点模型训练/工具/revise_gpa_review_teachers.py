"""Preserve the measured ranking and revise only the selected GPA review teachers."""
import collections,csv,hashlib,json,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    old=BASE/'配置/teacher_plan_v0.1.json';original=old.read_bytes();plan=read(old)
    with (BASE/'教师分配/逐点候选排序.csv').open(encoding='utf-8-sig',newline='') as f:rankings=list(csv.DictReader(f))
    changes=[]
    for point,teacher in [('G1','metrabs-l-384'),('G6','metrabs-xl-384')]:
        p=next(p for p in plan['points'] if p['target_id']==point);r=next(r for r in rankings if r['target_id']==point and r['teacher']==teacher)
        changes.append({'point':point,'previous_review':p['review_teacher'],'new_review':teacher,'primary_unchanged':p['primary_teacher']})
        p['review_teacher']=teacher;p['review_source_index']=p['primary_source_index']
        p['review_pck05_pct']=float(r['pck05_pct']);p['review_nme']=float(r['nme']);p['review_epe_px']=float(r['epe_px'])
        p['pck_gap_pp']=p['primary_pck05_pct']-p['review_pck05_pct'];p['nme_gain_over_review']=p['review_nme']-p['primary_nme']
        p['review_selection_policy']='Prefer L/XL reviewer for these GPA points; measured ranking retained separately; combined gain not yet evaluated'
    teachers={p[k] for p in plan['points'] for k in ('primary_teacher','review_teacher')}
    plan.update(version='0.2',review_revision={'date':'2026-11-13','reason':'User prefers a larger GPA review model',
        'original_plan_sha256':hashlib.sha256(original).hexdigest(),'changes':changes,'joint_fusion_gain_measured':False},teacher_models_including_review=len(teachers))
    save(BASE/'配置/teacher_plan_v0.2.json',plan);assert old.read_bytes()==original
    registry=BASE/'配置/teacher_registry.json';history=BASE/'教师分配/历史/v0.1';history.mkdir(parents=True,exist_ok=True)
    for p in [registry,BASE/'教师分配/69点教师逐点分配.csv']:
        if not (history/p.name).exists():shutil.copyfile(p,history/p.name)
    info=read(registry);info['teachers']=[p for p in info['teachers'] if p['model_id'] in teachers]
    for p in info['teachers']:
        p['primary_point_count']=sum(x['primary_teacher']==p['model_id'] for x in plan['points']);p['review_point_count']=sum(x['review_teacher']==p['model_id'] for x in plan['points'])
    info['primary_and_review_models']=len(teachers);info['teacher_plan_version']='0.2';save(registry,info)
    fields=['target_index','target_id','label','group','primary_teacher','primary_source_index','review_teacher','review_source_index',
          'criterion','reference_count','primary_pck05_pct','primary_nme','primary_epe_px','review_pck05_pct','review_nme','pck_gap_pp','nme_gain_over_review','review_selection_policy']
    with (BASE/'教师分配/69点教师逐点分配.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:p.get(k,'Original per-point measured ranking') for k in fields} for p in plan['points'])
    save(BASE/'验收记录/gpa_review_revision_2026-11-13.json',{'date':'2026-11-13','changes':changes,'primary_teacher_plan_unchanged':True,
         'teachers':sorted(teachers),'teacher_count':len(teachers),'old_plan_preserved':True,'measured_rankings_unchanged':True,'new_model_run':False})
    print(json.dumps({'teacher_count':len(teachers),'changes':changes},ensure_ascii=False))
if __name__=='__main__':main()
