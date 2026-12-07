"""One largest released variant per selected family; keep finished face labels valid."""
import copy,csv,json,collections
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE/'训练程序'
ACTIVE=['dwpose-l-384','rtmw-l-384','vitpose-plus-h-133','sapiens2-5b','metrabs-xl-384']
def main():
    old=json.loads((BASE/'方案归档/five_teacher_before_001/schemas/teacher_plan.json').read_text());new=copy.deepcopy(old)
    ranked=collections.defaultdict(list)
    with (BASE/'教师分配/逐点候选排序.csv').open(encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):ranked[row['target_id']].append(row)
    sapiens={p['target_index']:p['model_index'] for p in json.loads((BASE.parent/'Sapiens2教师实验/schema/target69_alignment.json').read_text())['points'] if p['mapping_status']=='strict'}
    def source_index(teacher,j):
        if 23<=j<61:
            p=old['points'][j];return p['primary_source_index'] if teacher=='dwpose-l-384' else p['review_source_index']
        return sapiens[j] if teacher=='sapiens2-5b' else j-61 if teacher=='metrabs-xl-384' else j
    for p in new['points']:
        j=p['target_index'];previous={k:p.get(k) for k in ('primary_teacher','review_teacher')}
        if j>=61:primary='metrabs-xl-384';review=None
        elif j>=23:primary='dwpose-l-384';review='rtmw-l-384'
        else:
            candidates=[r['teacher'] for r in ranked[p['target_id']] if r['teacher'] in ACTIVE and r['teacher']!='dwpose-l-384']
            primary,review=candidates[:2]
        p['primary_teacher']=primary;p['primary_source_index']=source_index(primary,j)
        p['review_teacher']=review;p['review_source_index']=source_index(review,j) if review else None
        p['previous_recipe_assignment']=previous;p['selection_policy']='One largest selected variant per family; rank retained common-point candidates; keep face teacher; XL for GPA8'
        for field in ['primary_pck05_pct','primary_nme','primary_epe_px','review_pck05_pct','review_nme','pck_gap_pp','nme_gain_over_review']:
            p.pop(field,None)
        for prefix,teacher in [('primary',primary),('review',review)]:
            row=next((r for r in ranked[p['target_id']] if r['teacher']==teacher),None)
            if row:
                for field,out in [('pck05_pct','pck05_pct'),('nme','nme'),('epe_px','epe_px')]:p[prefix+'_'+out]=float(row[field])
    new.update(date='2026-11-15',version='0.3',status='five_family_training_recipe_not_new_accuracy_result',teacher_models_including_review=5,
        active_teachers=ACTIVE,primary_teacher_distribution=dict(collections.Counter(p['primary_teacher'] for p in new['points'])),
        camera_policy='provided-intrinsics-or-default-fov55-v1',new_composition_gain_measured=False,
        gpa_review_policy='No second version of the same family; no independent GPA8 reviewer in this recipe')
    new.pop('review_revision',None)
    assert {p[k] for p in new['points'] for k in ('primary_teacher','review_teacher') if p[k]}==set(ACTIVE)
    for teacher in ['dwpose-l-384']:
        def mapping(plan):return [(p['target_index'],p['primary_source_index'] if p['primary_teacher']==teacher else p['review_source_index']) for p in plan['points'] if teacher in (p['primary_teacher'],p['review_teacher'])]
        assert mapping(old)==mapping(new)
    raw=json.dumps(new,ensure_ascii=False,indent=2)+'\n'
    (ROOT/'schemas/teacher_plan.json').write_text(raw,encoding='utf-8');(BASE/'配置/teacher_plan_v0.3.json').write_text(raw,encoding='utf-8')
    (ROOT/'schemas/teacher_plan_v0_2_legacy.json').write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (BASE/'教师分配/69点教师逐点分配_v0.3.csv').open('w',encoding='utf-8-sig',newline='') as output:
        fields=['target_index','target_id','label','group','primary_teacher','primary_source_index','review_teacher','review_source_index'];writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader()
        for p in new['points']:writer.writerow({k:p.get(k) for k in fields})
    print(json.dumps({'active':ACTIVE,'primary':new['primary_teacher_distribution'],'review':dict(collections.Counter(p['review_teacher'] for p in new['points'] if p['review_teacher']))}))
if __name__=='__main__':main()
