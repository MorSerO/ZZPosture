"""Verify known source upgrades and the explicit full-to-quick validation transition."""
from pathlib import Path
import re

from .common import ROOT, digest, read, save, sha, workspace
from .batching import FLASH_IMAGE_STAGES, valid_flash_batch
from .val_profile import quick_validation


def snapshot_hashes(run):
    code = run / 'code'
    return {p.relative_to(code).as_posix(): sha(p) for p in sorted(code.rglob('*.py')) if '__pycache__' not in p.parts}


def resume_input_upgrade(restored, signature_values, config, run_dir, *, allow_batch_change=False):
    old_source = restored.get('source_signature')
    variant, stage = signature_values['variant'], signature_values['stage']
    old_run = restored.get('run_id', '')
    if not isinstance(old_run, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}_' + re.escape(variant + '_' + stage) + r'_\d+', old_run):
        return False
    if not old_source:
        return False
    try:
        epoch_manifest = ROOT / 'cloud/epoch_validation_sources.json'
        quick_manifest = ROOT / 'cloud/quick_validation_sources.json'
        batch_manifest = ROOT / 'cloud/local_batch_sources.json'
        disk_manifest = ROOT / 'cloud/local_disk_sources.json'
        batch_protocol = read(batch_manifest) if batch_manifest.is_file() else {}
        disk_protocol = read(disk_manifest) if disk_manifest.is_file() else {}
        local_disk = signature_values['source'] == disk_protocol.get('new_source')
        local_batches = signature_values['source'] == batch_protocol.get('new_source')
        if quick_manifest.is_file():
            protocol = read(quick_manifest)
        else:
            protocol = read(epoch_manifest) if epoch_manifest.is_file() else read(ROOT / 'cloud/student_speed_sources.json')
        if local_disk:
            protocol = disk_protocol
        elif local_batches:
            protocol = batch_protocol
        accepted = protocol.get('accepted_from', [protocol.get('old_source')])
        if old_source not in (*accepted, protocol['new_source']) or signature_values['source'] != protocol['new_source']:
            return False
        if digest(snapshot_hashes(run_dir)) != protocol['new_source']:
            return False
        previous = workspace(config, 'runs', '_test' if signature_values['tiny'] else variant, old_run)
        request = read(previous / 'request.json')
        if request['source_signature'] != old_source or digest(snapshot_hashes(previous)) != old_source:
            return False
        prior_config = request['config']
        previous_limit = prior_config.get('validation_samples',1024)
        changed = previous_limit != signature_values['validation_samples'] or quick_validation(prior_config) != quick_validation(config)
        if changed and (not quick_manifest.is_file() or not quick_validation(config) or previous_limit is not None):
            return False
        original = {**signature_values,'source':old_source,'validation_samples':previous_limit}
        if not quick_validation(prior_config):original.pop('epoch_validation_profile',None)
        batch_change = None
        if digest(original) != restored['signature'] and (local_batches or local_disk) and allow_batch_change:
            if variant != 'flash' or stage not in FLASH_IMAGE_STAGES:
                return False
            old_params = read(previous / 'run.json')['params']
            new_params = signature_values['params']
            if not valid_flash_batch(old_params) or not valid_flash_batch(new_params):
                return False
            old_batch = {key: old_params[key] for key in ('batch_size', 'grad_accum')}
            original['params'] = {**new_params, **old_batch}
            if original['params'] != old_params:
                return False
            batch_change = {'previous': old_batch, 'current': {key: new_params[key] for key in old_batch}}
        if digest(original) != restored['signature']:
            return False
    except (ValueError, OSError, KeyError, TypeError):
        return False
    proof = {'previous_run': old_run, 'previous_source': old_source,
         'current_source': signature_values['source'], 'checkpoint_step': restored['global_step'],
         'training_settings_matched': True, 'previous_source_snapshot_verified': True,
         'validation_profile_changed': changed, 'previous_validation_samples': previous_limit,
         'validation_samples': signature_values['validation_samples']}
    if batch_change is not None:
        proof['batch_change'] = batch_change
    save(run_dir / 'input_upgrade_resume.json', proof)
    return proof
