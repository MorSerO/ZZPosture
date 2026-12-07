"""Build a per-point teacher plan from sealed evaluations; no model training."""
from __future__ import annotations
import csv,hashlib,json,math
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];PROJECT=ROOT.parent
DATE='2026-11-13'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def csv_write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    source_paths={
      'target69':PROJECT/'output/research/69点候选点表与指标依赖.json',
      'public23':PROJECT/'Sapiens2教师实验/实验报告/2026-11-12_full_001_分析001/tables/joints_all_metrics.csv',
      'face38':PROJECT/'133点模型测试/实验报告/20261109_full_cuda_001_分析001/tables/joints_all_metrics.csv',
      'gpa8':PROJECT/'34点模型测试/实验报告/20261108_full_gpu_001_分析001/tables/joints_all_metrics.csv'}
    original={k:sha(p) for k,p in source_paths.items()}
    target=read(source_paths['target69']);points=target['points'];assert len(points)==69
    public=load_csv(source_paths['public23']);face=load_csv(source_paths['face38']);gpa=load_csv(source_paths['gpa8'])
    public_mapping=read(PROJECT/'Sapiens2教师实验/schema/public23.json')['model_indices']
    rows=[];details=[];candidates=[]
    for point in points:
        pid=point['id'];idx=point['target_index']
        if idx<23:
            pool=[r for r in public if int(r['joint_index'])==point['source_index_wholebody133']]
            group='body17' if idx<17 else 'foot6';criterion='PCK.05降序，NME升序打破同分'
            ranked=sorted(pool,key=lambda r:(-float(r['pck_bboxdiag_005_pct']),float(r['normalized_mean_error']),r['model_id']))
        elif idx<61:
            pool=[r for r in face if int(r['joint_index'])==point['source_index_wholebody133']]
            group='face38';criterion='NME升序，EPE升序打破同分'
            ranked=sorted(pool,key=lambda r:(float(r['normalized_mean_error']),float(r['mean_error_px']),r['model_id']))
        else:
            pool=[r for r in gpa if int(r['joint_index'])==point['source_index_gpa34']]
            group='gpa8';criterion='2D PCK.05降序，2D NME升序打破同分'
            ranked=sorted(pool,key=lambda r:(-float(r['pck_bboxdiag_005_pct']),float(r['normalized_mean_error']),r['model_id']))
        assert len(ranked)==(9 if idx<23 else 8 if idx<61 else 4)
        best,second=ranked[:2]
        def source_index(model):
            if model=='sapiens2-5b':return public_mapping[point['source_index_wholebody133']]
            if model.startswith('metrabs'):return point['source_index_gpa34']
            return point['source_index_wholebody133']
        count=int(best.get('labelled_keypoints',best.get('count')))
        row={'target_index':idx,'target_id':pid,'label':point['label'],'group':group,
             'primary_teacher':best['model_id'],'primary_source_index':source_index(best['model_id']),
             'review_teacher':second['model_id'],'review_source_index':source_index(second['model_id']),
             'criterion':criterion,'reference_count':count,
             'primary_pck05_pct':float(best['pck_bboxdiag_005_pct']),'primary_nme':float(best['normalized_mean_error']),
             'primary_epe_px':float(best['mean_error_px']),
             'review_pck05_pct':float(second['pck_bboxdiag_005_pct']),'review_nme':float(second['normalized_mean_error']),
             'pck_gap_pp':float(best['pck_bboxdiag_005_pct'])-float(second['pck_bboxdiag_005_pct']),
             'nme_gain_over_review':float(second['normalized_mean_error'])-float(best['normalized_mean_error'])}
        rows.append(row)
        details.append({**row,'mapping_status':'matching_source_schema',
          'evidence_scope':'fixed COCO selection cohort' if idx<61 else 'GPA cropped test subset',
          'teacher_coordinate_source':'2D original-image pixels','point_estimate_selection_only':True,
          'deployment_domain_validated':False,'primary_pseudo_label_generated':False})
        for rank,r in enumerate(ranked,1):
            candidates.append({'target_id':pid,'teacher_rank':rank,'teacher':r['model_id'],'pck05_pct':float(r['pck_bboxdiag_005_pct']),
                               'nme':float(r['normalized_mean_error']),'epe_px':float(r['mean_error_px']),
                               'reference_count':int(r.get('labelled_keypoints',r.get('count'))),'criterion':criterion})
    assert len(rows)==69 and len({r['target_id'] for r in rows})==69 and len(candidates)==543
    assert Counter(r['primary_teacher'] for r in rows)==Counter({'dwpose-l-384':38,'sapiens2-5b':9,'vitpose-plus-h-133':8,
       'vitpose-plus-l-133':5,'rtmw-l-256':1,'metrabs-xl-384':6,'metrabs-l-384':1,'metrabs-s-384':1})
    # Derive the left/right permutation from the fixed semantic target IDs.
    pairs=[('C1','C2'),('C3','C4'),('C5','C6'),('C7','C8'),('C9','C10'),('C11','C12'),('C13','C14'),('C15','C16'),
      ('W17','W20'),('W18','W21'),('W19','W22'),('F0','F16'),('F4','F12'),('F17','F26'),('F21','F22'),
      ('F31','F35'),('F32','F34'),('F36','F45'),('F37','F44'),('F38','F43'),('F39','F42'),('F40','F47'),('F41','F46'),
      ('F48','F54'),('F60','F64')]
    lookup={p['id']:p['target_index'] for p in points};flip=list(range(69))
    for a,b in pairs:flip[lookup[a]],flip[lookup[b]]=lookup[b],lookup[a]
    assert sorted(flip)==list(range(69)) and all(flip[flip[i]]==i for i in range(69))
    save(ROOT/'配置/target69_training_schema.json',{'date':DATE,'index_base':0,'keypoints':69,'coordinate_dimension':2,
         'source_schema_sha256':original['target69'],'points':points,'flip_indices':flip,
         'groups':{'body17':list(range(17)),'foot6':list(range(17,23)),'face38':list(range(23,61)),'gpa8':list(range(61,69))}})
    save(ROOT/'配置/teacher_plan_v0.1.json',{'date':DATE,'status':'initial_selection_not_training_results',
          'target_points':69,'primary_teacher_distribution':dict(Counter(r['primary_teacher'] for r in rows)),
          'selection_is_not_unseen_test_evidence':True,'same_teachers_for_flash_and_max':True,
          'primary_ground_truth_precedence':True,'sapiens2_face_candidates_excluded':True,
          'teacher_original_responses_are_not_comparable_probabilities':True,
          'fusion_status':'not_fitted_or_validated','points':details,
          'source_files':{k:{'relative_path':p.relative_to(PROJECT).as_posix(),'sha256':original[k]} for k,p in source_paths.items()}})
    csv_write(ROOT/'教师分配/69点教师逐点分配.csv',rows);csv_write(ROOT/'教师分配/逐点候选排序.csv',candidates)
    for k,p in source_paths.items():assert sha(p)==original[k]
    save(ROOT/'验收记录/teacher_selection.json',{'date':DATE,'target_points':69,'candidate_records':543,
          'primary_teacher_models':8,'all_points_have_primary_and_review_teacher':True,'flip_is_involution':True,
          'source_files_unchanged':True,'new_inference_performed':False,'new_training_performed':False,
          'selection_metrics':{'body17_and_foot6':'PCK@0.05, then NME','face38':'NME, then EPE','gpa8':'2D PCK@0.05, then 2D NME'},
          'primary_teacher_distribution':dict(Counter(r['primary_teacher'] for r in rows))})
    print(json.dumps({'points':69,'candidates':543,'distribution':dict(Counter(r['primary_teacher'] for r in rows))},ensure_ascii=False))

if __name__=='__main__':main()
