"""Audit saved predictions and make report assets without model inference."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import types

sys.dont_write_bytecode = True
EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parent
RUN = EXPERIMENT/'实验/20261108_full_gpu_001'
OUT = EXPERIMENT/'实验报告/20261108_full_gpu_001_分析001'
os.environ['MPLCONFIGDIR'] = str(EXPERIMENT/'.cache/matplotlib')

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT/'tables'/name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def near(actual, expected, label, atol=1e-7):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol, err_msg=label)


def errors(xy, xyz, gt2, gt3, diagonal):
    e2 = np.linalg.norm(xy.astype(np.float64)-gt2, axis=-1)
    nme = e2/diagonal[:, None]
    pred = xyz.astype(np.float64)
    absolute = np.linalg.norm(pred-gt3, axis=-1)
    relative = np.linalg.norm((pred-pred[:, :1])-(gt3-gt3[:, :1]), axis=-1)
    x0 = pred-pred.mean(axis=1, keepdims=True)
    y0 = gt3-gt3.mean(axis=1, keepdims=True)
    u, s, vh = np.linalg.svd(np.einsum('bni,bnj->bij', x0, y0))
    signs = np.ones_like(s)
    signs[:, -1] = np.where(np.linalg.det(u@vh) < 0, -1., 1.)
    rotation = (u*signs[:, None, :])@vh
    scale = np.sum(s*signs, axis=1)/np.sum(x0*x0, axis=(1, 2))
    aligned = scale[:, None, None]*(x0@rotation)+gt3.mean(axis=1, keepdims=True)
    pa = np.linalg.norm(aligned-gt3, axis=-1)
    return e2, nme, absolute, relative, pa


def metrics(e2, nme, absolute, relative, pa, axis=None):
    return {
        'pck_bboxdiag_005_pct': np.mean(nme <= .05, axis=axis)*100,
        'pck_bboxdiag_010_pct': np.mean(nme <= .10, axis=axis)*100,
        'mean_error_px': np.mean(e2, axis=axis),
        'normalized_mean_error': np.mean(nme, axis=axis),
        'absolute_mpjpe_mm': np.mean(absolute, axis=axis),
        'root_relative_mpjpe_mm': np.mean(relative, axis=axis),
        'pa_mpjpe_mm': np.mean(pa, axis=axis),
        'pck3d_150mm_pct': np.mean(relative <= 150., axis=axis)*100,
    }


def figure(name):
    path = OUT/'figures'/name
    plt.savefig(path, dpi=190, bbox_inches='tight', metadata={'Software': None})
    plt.close()


def heatmap(name, values, labels, title, cmap='viridis', percent=False):
    fig, ax = plt.subplots(figsize=(9, max(4, len(labels)*.26+1.1)))
    pic = ax.imshow(values, aspect='auto', cmap=cmap, vmin=0 if percent else None,
                    vmax=100 if percent else None)
    ax.set_xticks(range(4), SHORT)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            rgba = pic.cmap(pic.norm(values[i,j]))
            dark = .2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2] < .48
            ax.text(j, i, f'{values[i,j]:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if dark else '#102030')
    fig.colorbar(pic, ax=ax, label='%' if percent else 'mm')
    fig.tight_layout()
    figure(name)


SHORT = ['S256', 'S384', 'L384', 'XL384']
COLORS = ['#2878a5', '#2c9b8f', '#e49d35', '#bd5266']


def main():
    for name in ['figures', 'tables', 'audit', 'code']:
        (OUT/name).mkdir(parents=True, exist_ok=True)
    if (OUT/'audit/report_finalized.json').exists():
        raise RuntimeError('This report is finalized; choose another analysis identifier.')
    font = font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    before = {p.relative_to(RUN).as_posix(): sha(p) for p in RUN.rglob('*') if p.is_file()}
    manifest = read(RUN/'checksums.json')
    for relative, expected in manifest.items():
        if before.get(relative) != expected:
            raise AssertionError('original run checksum mismatch: '+relative)
    code_manifest = read(RUN/'code_hashes.json')
    for relative, expected in code_manifest.items():
        assert sha(RUN/'code'/relative) == expected, relative
    config = read(RUN/'config.json')
    assert config['stage'] == 'full' and config['images'] == 1000
    # Load the retained metric/data definitions, without writing into the run.
    module = types.ModuleType('retained_gpa_metrics')
    module.__file__ = str(RUN/'code/metrabs_bench/data_metrics.py')
    sys.modules[module.__name__] = module
    exec(compile(Path(module.__file__).read_text(encoding='utf-8'), module.__file__, 'exec'), module.__dict__)
    dataset_path = EXPERIMENT/'数据/GPA/subsets/gpa_cropped_test_1000_20261108_001'
    dataset = module.GPADataset(dataset_path, verify_hashes=True)
    samples = dataset.samples
    ids = np.array([s.annotation_id for s in samples])
    assert config['selected_annotation_ids'] == ids.tolist()
    assert config['dataset_fingerprint'] == dataset.fingerprint
    gt2 = np.stack([s.gt2d for s in samples])
    gt3 = np.stack([s.gt3d for s in samples])
    diagonal = np.array([s.bbox_diag for s in samples])
    cameras = np.array([s.camera_id for s in samples])
    selected = read(RUN/'inputs/selected_samples.json')
    for sample, row in zip(samples, selected):
        assert sample.annotation_id == row['annotation_id']
        near(sample.bbox_xywh, row['tight_bbox_xywh'], 'selected bbox')
        near(sample.intrinsic, row['intrinsic_matrix'], 'selected camera')
    rng = np.random.default_rng(20261108)
    resamples = np.concatenate([rng.choice(np.flatnonzero(cameras == camera), size=(2000, 200), replace=True)
                               for camera in sorted(set(cameras))], axis=1)
    models, bodies, joints, camera_rows, curves, checks, arrays, image_statistics = [], [], [], [], [], [], {}, []
    bootstraps, cases = [], []
    for model_index, model_id in enumerate(config['model_ids']):
        folder = RUN/'models'/model_id
        result = read(folder/'result.json')
        original = result['summary']
        entry = read(RUN/'entries'/f'{model_id}.json')
        env = read(folder/'environment.json')
        mapping = read(folder/'joint_mapping.json')
        assert result['state'] == 'computed' and result['annotation_ids'] == ids.tolist()
        assert not (folder/'failure.json').exists()
        assert result['dataset_fingerprint'] == dataset.fingerprint
        assert result['archive_sha256'] == entry['archive_sha256']
        archive = EXPERIMENT/entry['archive']
        assert sha(archive) == entry['archive_sha256']
        for member in entry['files']:
            assert sha(EXPERIMENT/entry['extract_dir']/member['path']) == member['sha256']
        with np.load(folder/'predictions.npz', allow_pickle=False) as z:
            data = {name: z[name] for name in z.files}
        assert np.array_equal(data['annotation_ids'], ids) and np.array_equal(data['image_ids'], ids)
        xy, xyz = data['poses2d'], data['poses3d']
        assert xy.shape == (1000, 34, 2) and xyz.shape == (1000, 34, 3)
        assert np.isfinite(xy).all() and np.isfinite(xyz).all()
        indices = module.joint_order_indices(mapping['native_names'])
        assert indices.tolist() == mapping['gpa_order_from_native_indices']
        assert np.array_equal(xy, data['poses2d_native'][:, indices])
        assert np.array_equal(xyz, data['poses3d_native'][:, indices])
        line_count = 0
        with (folder/'predictions.jsonl').open(encoding='utf-8') as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                assert row['annotation_id'] == int(ids[i]) and row['camera_id'] == cameras[i]
                for key, stored in [('poses2d_gpa34', xy), ('poses3d_gpa34', xyz),
                                     ('poses2d_native', data['poses2d_native']), ('poses3d_native', data['poses3d_native'])]:
                    assert np.array_equal(np.asarray(row[key], dtype=np.float32), stored[i])
                near(row['pose_api_ms'], data['pose_api_ms'][i], 'JSONL api timing')
                near(row['pose_pipeline_ms'], data['pose_pipeline_ms'][i], 'JSONL pipeline timing')
                line_count += 1
        assert line_count == 1000 and len(set(result['annotation_ids'])) == 1000
        e2, nme, absolute, relative, pa = errors(xy, xyz, gt2, gt3, diagonal)
        overall = metrics(e2, nme, absolute, relative, pa)
        for key, value in overall.items():
            expected = original['pck3d_150mm']*100 if key == 'pck3d_150mm_pct' else original[key]
            near(value, expected, model_id+' summary '+key)
        near(np.percentile(e2, 95), original['p95_2d_error_px'], 'EPE P95')
        near(np.percentile(relative, 95), original['p95_root_relative_3d_error_mm'], 'relative 3D P95')
        inst = csv_rows(folder/'per_instance.csv')
        per_image = metrics(e2, nme, absolute, relative, pa, axis=1)
        for i, row in enumerate(inst):
            assert int(row['annotation_id']) == int(ids[i])
            for key, value in per_image.items():
                key_csv = 'pck3d_150mm' if key == 'pck3d_150mm_pct' else key
                if key.startswith('pck_bboxdiag_'):
                    key_csv = 'pck05_pct' if '_005_' in key else 'pck10_pct'
                expected = float(row[key_csv])*(100 if key == 'pck3d_150mm_pct' else 1)
                near(value[i], expected, 'per-image '+key)
            near(float(row['total_ms']), data['pose_pipeline_ms'][i], 'instance total ms')
            near(float(row['pose_api_ms']), data['pose_api_ms'][i], 'instance api ms')
        read_ms = np.array([float(row['read_decode_ms']) for row in inst])
        near(read_ms.mean(), original['mean_read_decode_ms'], 'read mean')
        for prefix, values in [('pose_pipeline', data['pose_pipeline_ms']), ('pose_api', data['pose_api_ms'])]:
            assert np.isfinite(values).all() and (values > 0).all()
            near(values.mean(), original['mean_'+prefix+'_ms'], prefix+' mean')
            near(np.percentile(values, 95), original['p95_'+prefix+'_ms'], prefix+' P95')
        near(1000/data['pose_pipeline_ms'].mean(), original['pose_pipeline_persons_per_second'], 'throughput')
        observed_bodies = {r['body_part_id']: r for r in csv_rows(folder/'per_body_part.csv')}
        for part_id, label, points in module.GPA_BODY_PARTS:
            point_array = np.array(points)
            part = {k: float(v) for k, v in metrics(e2[:, points], nme[:, points], absolute[:, points],
                                                  relative[:, points], pa[:, points]).items()}
            for key, value in part.items():
                if key != 'pck3d_150mm_pct':
                    near(value, float(observed_bodies[part_id][key]), part_id+' '+key)
            bodies.append({'model_id': model_id, 'model': SHORT[model_index], 'body_part_id': part_id,
                           'body_part': label, 'joints_per_person': len(points), 'points': 1000*len(points), **part})
        observed_joints = csv_rows(folder/'per_joint.csv')
        for j, (name, label) in enumerate(zip(module.GPA_JOINT_NAMES, module.GPA_JOINT_LABELS)):
            row = {k: float(v) for k, v in metrics(e2[:, j], nme[:, j], absolute[:, j], relative[:, j], pa[:, j]).items()}
            for key, value in row.items():
                if key != 'pck3d_150mm_pct':
                    near(value, float(observed_joints[j][key]), name+' '+key)
            joints.append({'model_id': model_id, 'model': SHORT[model_index], 'joint_index': j,
                           'joint_name': name, 'joint_cn': label, 'count': 1000, **row})
        for camera in sorted(set(cameras)):
            mask = cameras == camera
            values = metrics(e2[mask], nme[mask], absolute[mask], relative[mask], pa[mask])
            camera_rows.append({'model_id': model_id, 'model': SHORT[model_index], 'camera_id': camera,
                                'images': int(mask.sum()), **{k: float(v) for k, v in values.items()}})
        for threshold in np.linspace(0, .15, 151):
            curves.append({'model_id': model_id, 'kind': '2D_bboxdiag', 'threshold': float(threshold),
                           'pck_pct': float(np.mean(nme <= threshold)*100)})
        for threshold in np.arange(0, 301, 2):
            curves.append({'model_id': model_id, 'kind': '3D_root_mm', 'threshold': int(threshold),
                           'pck_pct': float(np.mean(relative <= threshold)*100)})
        projected = xyz[..., :2].astype(np.float64)/xyz[..., 2:3]
        kk = np.stack([s.intrinsic for s in samples]).astype(np.float32)
        projected = projected*np.stack([kk[:, 0, 0], kk[:, 1, 1]], axis=1)[:, None]+kk[:, None, :2, 2]
        projection_error = float(np.linalg.norm(projected-xy, axis=-1).max())
        assert projection_error < .01
        boot = {key: per_image[key][resamples].mean(axis=1)
                for key in ['pck_bboxdiag_005_pct', 'root_relative_mpjpe_mm', 'mean_error_px']}
        bootstraps.append(boot)
        crop_counts, all_counts = entry['variable_counts']['crop_model'], entry['variable_counts']['whole_saved_model']
        row = {**{key: float(value) for key, value in overall.items()}, 'code': f'M{model_index+1:02d}',
               'model_id': model_id, 'model': SHORT[model_index], 'backbone': entry['backbone'],
               'input_hw': entry['input_hw'], 'input_height': entry['input_hw'][0],
               'input_width': entry['input_hw'][1], 'pose_float_M': crop_counts['floating_point_elements']/1e6,
               'pose_trainable_float_M': crop_counts['trainable_floating_point_elements']/1e6,
               'whole_float_M': all_counts['floating_point_elements']/1e6,
               'archive_bytes': entry['archive_bytes'], 'unpacked_bytes': entry['unpacked_bytes'],
               'archive_sha256': entry['archive_sha256'],
               'pipeline_mean_ms': float(data['pose_pipeline_ms'].mean()),
               'pipeline_median_ms': float(np.median(data['pose_pipeline_ms'])),
               'pipeline_p95_ms': float(np.percentile(data['pose_pipeline_ms'], 95)),
               'pipeline_p99_ms': float(np.percentile(data['pose_pipeline_ms'], 99)),
               'api_mean_ms': float(data['pose_api_ms'].mean()),
               'api_p95_ms': float(np.percentile(data['pose_api_ms'], 95)),
               'read_decode_mean_ms': float(read_ms.mean()),
               'persons_per_second': float(1000/data['pose_pipeline_ms'].mean()),
               'p95_error_px': float(np.percentile(e2, 95)),
               'p95_root_error_mm': float(np.percentile(relative, 95)),
               'pelvis_absolute_error_mm': float(absolute[:, 0].mean()),
               'root_relative_excluding_root_mm': float(relative[:, 1:].mean()),
               'depth_bias_mm': float((xyz[:, 0, 2]-gt3[:, 0, 2]).mean()),
               **{key: original[key] for key in ['data_check_seconds', 'model_load_seconds', 'first_execute_seconds',
                                                'warmup_seconds', 'measured_loop_seconds', 'worker_wall_seconds']},
               'gpu_accepted': False, 'original_acceptance': read(folder/'acceptance.json'),
               'environment': env, 'projection_consistency_max_px': projection_error}
        for key, bootstrap in boot.items():
            low, high = np.percentile(bootstrap, [2.5, 97.5])
            row[key+'_ci_low'], row[key+'_ci_high'] = float(low), float(high)
        proof = read(RUN/'logs'/f'{model_id}_placement.json')
        assert not proof['heavy_op_placement_counts']
        assert env['convolution_probe']['passed'] and env['convolution_probe']['output_device'] == 'GPU:0'
        log = (RUN/'logs'/f'{model_id}.log').read_text(encoding='utf-8')
        assert '"completed": 1000' in log and '"event": "computed"' in log
        checks.append({'model_id': model_id, 'predictions': 1000, 'points': 34000,
                       'numeric_recalculation': 'passed', 'raw_formats_equal': True,
                       'archive_and_members_hashes': 'passed', 'gpu_conv_probe': 'passed',
                       'model_heavy_op_evidence': 'empty', 'original_gpu_acceptance': 'failed',
                       'projection_consistency_max_px': projection_error})
        models.append(row)
        for key, value in [('e2', e2), ('nme', nme), ('absolute', absolute), ('relative', relative), ('pa', pa),
                           ('pipeline', data['pose_pipeline_ms']), ('api', data['pose_api_ms']), ('xy', xy)]:
            arrays[model_id+'__'+key] = value
        image_statistics.append(per_image)
        cases.append(xy)
        print('Audited', model_id, 'PCK05', row['pck_bboxdiag_005_pct'], flush=True)
    comparisons = []
    for a in range(4):
        for b in range(a):
            delta = bootstraps[a]['pck_bboxdiag_005_pct']-bootstraps[b]['pck_bboxdiag_005_pct']
            lo, hi = np.percentile(delta, [2.5, 97.5])
            comparisons.append({'a': models[a]['model'], 'b': models[b]['model'],
                                'delta_pck_pp': models[a]['pck_bboxdiag_005_pct']-models[b]['pck_bboxdiag_005_pct'],
                                'ci_low_pp': float(lo), 'ci_high_pp': float(hi),
                                'delta_root_mpjpe_mm': models[a]['root_relative_mpjpe_mm']-models[b]['root_relative_mpjpe_mm'],
                                'pipeline_latency_ratio': models[a]['pipeline_mean_ms']/models[b]['pipeline_mean_ms']})
    startup = read(EXPERIMENT/'启动记录/20261108_full_wsl_001/startup.json')
    facts = {'date': date.today().isoformat(), 'run_id': RUN.name,
             'run_directory': RUN.relative_to(PROJECT).as_posix(),
             'original_run_state': read(RUN/'status.json'), 'startup_elapsed_seconds': startup['elapsed_seconds'],
             'data_complete': True, 'numeric_audit_passed': True, 'gpu_model_placement_verified': False,
             'dataset': dataset.audit, 'models': models, 'body_parts': bodies, 'joints': joints,
             'camera_rows': camera_rows, 'comparisons': comparisons,
             'bootstrap': {'replicates': 2000, 'seed': 20261108, 'unit': 'image',
                           'stratified_by': 'camera_id; retain 200 images per camera',
                           'scope': 'descriptive within this convenience subset, no subject-independent population claim'},
             'original_run_files': len(before), 'original_manifest_verified_files': len(manifest),
             'checks': checks, 'original_summary_sha256': before['summary.json'],
             'original_config_sha256': before['config.json'], 'inference_rerun': False}
    # Save clean numeric tables independently of the rejected automatic summary.
    flat_keys = [k for k in models[0] if k not in {'environment', 'original_acceptance', 'input_hw'}]
    write_csv('models_accuracy_speed.csv', [{k: r[k] for k in flat_keys} for r in models])
    write_csv('body_parts_all_metrics.csv', bodies)
    write_csv('joints_all_metrics.csv', joints)
    write_csv('camera_groups.csv', camera_rows)
    write_csv('paired_comparisons.csv', comparisons)
    write_csv('pck_curves.csv', curves)
    for rows, key, label, name in [(bodies, 'body_part_id', 'body_part', 'body_parts_pck05_wide.csv'),
                                    (joints, 'joint_name', 'joint_cn', 'joints_pck05_wide.csv')]:
        first = [r for r in rows if r['model_id'] == models[0]['model_id']]
        wide = []
        for item in first:
            row = {key: item[key], label: item[label]}
            row.update({m['model']: next(r['pck_bboxdiag_005_pct'] for r in rows
                         if r['model_id'] == m['model_id'] and r[key] == item[key]) for m in models})
            wide.append(row)
        write_csv(name, wide)
    np.savez_compressed(OUT/'audit/recalculated_arrays.npz', annotation_ids=ids, **arrays)
    save(OUT/'audit/checked_results.json', facts)
    save(OUT/'audit/original_run_hashes.json', before)
    save(OUT/'audit/bootstrap_settings.json', facts['bootstrap'])
    # Accuracy and uncertainty.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in [(axes[0], 'pck_bboxdiag_005_pct', '2D定位命中率（%）'),
                            (axes[1], 'root_relative_mpjpe_mm', '根点相对3D误差（mm）')]:
        values = np.array([m[key] for m in models])
        err = np.array([[m[key]-m[key+'_ci_low'] for m in models], [m[key+'_ci_high']-m[key] for m in models]])
        if 'pck' in key:
            ax.scatter(values, SHORT, c=COLORS, s=65, zorder=3)
        else:
            ax.barh(SHORT, values, color=COLORS, alpha=.88)
        ax.errorbar(values, SHORT, xerr=err, fmt='none', color='#152d40', capsize=4)
        ax.set_title(title); ax.grid(axis='x', alpha=.18);ax.set_axisbelow(True)
        ax.set_xlim(88 if 'pck' in key else 0, 100 if 'pck' in key else 82)
    fig.tight_layout();figure('01_accuracy.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, m in enumerate(models):
        nme = arrays[m['model_id']+'__nme'];rel = arrays[m['model_id']+'__relative']
        axes[0].plot(np.linspace(0, .15, 151), [np.mean(nme <= t)*100 for t in np.linspace(0, .15, 151)], label=m['model'], color=COLORS[i])
        axes[1].plot(np.arange(301), [np.mean(rel <= t)*100 for t in np.arange(301)], label=m['model'], color=COLORS[i])
    axes[0].axvline(.05, color='#777', ls='--', lw=.8);axes[0].axvline(.10, color='#777', ls='--', lw=.8)
    axes[1].axvline(150, color='#777', ls='--', lw=.8)
    for ax in axes:
        ax.set_ylabel('命中率（%）');ax.set_ylim(0, 101);ax.grid(alpha=.2);ax.legend(loc='lower right')
    axes[0].set_xlabel('2D误差 / 未扩框对角线');axes[1].set_xlabel('根点相对3D容忍距离（mm）')
    fig.tight_layout();figure('02_pck_curves.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    positions = np.arange(4)
    axes[0].bar(positions-.17, [m['pipeline_mean_ms'] for m in models], width=.34, label='均值', color='#2878a5')
    axes[0].bar(positions+.17, [m['pipeline_p95_ms'] for m in models], width=.34, label='P95', color='#e49d35')
    axes[0].set_xticks(positions, SHORT);axes[0].set_ylabel('pipeline延迟（ms/人体）');axes[0].legend();axes[0].grid(axis='y', alpha=.2)
    for i, m in enumerate(models):
        values = np.sort(arrays[m['model_id']+'__pipeline'])
        axes[1].plot(values, np.arange(1, 1001)/10, label=m['model'], color=COLORS[i])
    axes[1].set_xlabel('pipeline延迟（ms/人体）');axes[1].set_ylabel('累计图片比例（%）')
    axes[1].set_xlim(0, 150);axes[1].grid(alpha=.2);axes[1].legend()
    fig.tight_layout();figure('03_latency.png')
    fig, ax = plt.subplots(figsize=(11, 4.2));bottom = np.zeros(4)
    components = [('data_check_seconds', '数据核查'), ('model_load_seconds', '模型加载'),
                  ('first_execute_seconds', '首次调用'), ('warmup_seconds', '预热'), ('measured_loop_seconds', '1000张循环')]
    palette = ['#8198ac', '#39779f', '#b97c31', '#62a295', '#bd5266', '#d7dce0']
    for i, (key, label) in enumerate(components):
        values = np.array([m[key] for m in models]);ax.barh(SHORT, values, left=bottom, label=label, color=palette[i]);bottom += values
    rest = np.array([m['worker_wall_seconds'] for m in models])-bottom
    assert (rest >= 0).all()
    ax.barh(SHORT, rest, left=bottom, label='框架导入/其他', color=palette[-1])
    ax.set_xlabel('工作进程内部记录的相对耗时（秒）');ax.legend(ncol=3, fontsize=9, loc='lower right');ax.grid(axis='x', alpha=.2)
    fig.tight_layout();figure('04_time_components.png')
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, m in enumerate(models):
        ax.scatter(m['pipeline_mean_ms'], m['pck_bboxdiag_005_pct'], s=m['pose_float_M']*2.8+70, color=COLORS[i], alpha=.8, edgecolor='white')
        ax.annotate(m['model'], (m['pipeline_mean_ms'], m['pck_bboxdiag_005_pct']), xytext=(7, 7), textcoords='offset points')
    ax.plot([m['pipeline_mean_ms'] for m in sorted(models, key=lambda m:m['pipeline_mean_ms'])],
            [m['pck_bboxdiag_005_pct'] for m in sorted(models, key=lambda m:m['pipeline_mean_ms'])], color='#aaa', ls='--', zorder=0)
    ax.set_xlabel('本次pipeline观测延迟（ms/人体；姿态GPU算子验收未通过）');ax.set_ylabel('PCK@0.05（%）')
    ax.set_xlim(30, 85);ax.set_ylim(93.2, 96);ax.grid(alpha=.2)
    fig.tight_layout();figure('05_accuracy_speed.png')
    part_first = [r for r in bodies if r['model'] == SHORT[0]]
    values = np.array([[next(r['pck_bboxdiag_005_pct'] for r in bodies if r['model']==m and r['body_part_id']==part['body_part_id'])
                        for m in SHORT] for part in part_first])
    heatmap('06_body_pck.png', values, [r['body_part'] for r in part_first], '10部位 PCK@0.05（%）', percent=True)
    values = np.array([[next(r['root_relative_mpjpe_mm'] for r in bodies if r['model']==m and r['body_part_id']==part['body_part_id'])
                        for m in SHORT] for part in part_first])
    heatmap('07_body_3d.png', values, [r['body_part'] for r in part_first], '10部位 根点相对MPJPE（mm）', cmap='viridis_r')
    values = np.array([[next(r['pck_bboxdiag_005_pct'] for r in joints if r['model']==m and r['joint_index']==j)
                        for m in SHORT] for j in range(34)])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for panel, ax in enumerate(axes):
        part = values[panel*17:(panel+1)*17]
        ax.imshow(part, aspect='auto', cmap='viridis', vmin=0, vmax=100)
        ax.set_yticks(range(17), list(module.GPA_JOINT_LABELS[panel*17:(panel+1)*17]), fontsize=9)
        ax.set_xticks(range(4), SHORT)
        ax.set_title(f'点位{panel*17}-{panel*17+16}：PCK@0.05（%）')
        for i in range(17):
            for j in range(4):
                ax.text(j, i, f'{part[i,j]:.1f}', ha='center', va='center', fontsize=8.5, color='#102030')
    fig.tight_layout();figure('08_joints_pck.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for panel, (key, title, cmap) in enumerate([
        ('pck_bboxdiag_005_pct', '部位PCK@0.05（%）', 'viridis'),
        ('root_relative_mpjpe_mm', '根点相对MPJPE（mm）', 'viridis_r')]):
        part_values = np.array([[next(r[key] for r in bodies if r['model']==m and r['body_part_id']==p['body_part_id'])
                                for m in SHORT] for p in part_first])
        ax=axes[panel];plot=ax.imshow(part_values,aspect='auto',cmap=cmap,
                     vmin=0 if panel==0 else None,vmax=100 if panel==0 else None)
        ax.set_xticks(range(4),SHORT);ax.set_yticks(range(10),[r['body_part'] for r in part_first] if panel==0 else [])
        ax.set_title(title)
        for i in range(10):
            for j in range(4):
                rgba=plot.cmap(plot.norm(part_values[i,j]));dark=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]<.48
                ax.text(j,i,f'{part_values[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if dark else '#102030')
    fig.tight_layout();figure('11_body_comparison.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, m in enumerate(SHORT):
        rows = [r for r in camera_rows if r['model'] == m]
        axes[0].plot([r['camera_id'] for r in rows], [r['pck_bboxdiag_005_pct'] for r in rows], marker='o', label=m, color=COLORS[i])
        axes[1].plot([r['camera_id'] for r in rows], [r['root_relative_mpjpe_mm'] for r in rows], marker='o', label=m, color=COLORS[i])
    for ax in axes:ax.set_xlabel('相机组（各200张）');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('PCK@0.05（%）');axes[1].set_ylabel('根点相对MPJPE（mm）')
    fig.tight_layout();figure('09_camera_groups.png')
    # Deterministic illustration: median and maximum XL384 per-image EPE.
    epe = image_statistics[-1]['mean_error_px']
    case_indices = [int(np.argmin(np.abs(epe-np.median(epe)))), int(np.argmax(epe))]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for row_index, sample_index in enumerate(case_indices):
        with Image.open(samples[sample_index].image_path) as im:im = np.asarray(im.convert('RGB'))
        for col in range(4):
            ax = axes[row_index, col];ax.imshow(im)
            ax.scatter(gt2[sample_index, :, 0], gt2[sample_index, :, 1], s=9, c='#00c995', label='参考')
            ax.scatter(cases[col][sample_index, :, 0], cases[col][sample_index, :, 1], s=7, c='#ff8c21', label='预测')
            ax.set_xlim(0, 256);ax.set_ylim(256, 0);ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f"{SHORT[col]} | EPE {image_statistics[col]['mean_error_px'][sample_index]:.1f}px", fontsize=10)
            if col == 0:ax.set_ylabel(f"{'中位附近' if row_index==0 else '最大误差'}\nID {ids[sample_index]}")
    fig.tight_layout();figure('10_examples.png')
    save(OUT/'audit/example_selection.json', {'rule': 'XL384 image EPE nearest median and maximum',
                                            'annotation_ids': ids[case_indices].tolist()})
    after = {p.relative_to(RUN).as_posix(): sha(p) for p in RUN.rglob('*') if p.is_file()}
    assert before == after, 'original experiment changed during analysis'
    save(OUT/'audit/original_unchanged.json', {'unchanged': True, 'files_checked': len(before),
                                            'summary_sha256': before['summary.json']})
    shutil.copyfile(Path(__file__), OUT/'code'/Path(__file__).name)
    print('Audited original files:', len(before), 'Original state remains:', facts['original_run_state']['state'])
    print('Report asset directory:', OUT)


if __name__ == '__main__':
    main()
