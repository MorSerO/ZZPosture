#!/usr/bin/env bash
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
teacher_root="$(dirname -- "$root")/本地教师标注"
python="$teacher_root/.venv/bin/python"
cd "$root"

usage() {
    printf '%s\n' '用法: bash run_local.sh ready|check|pretrain|warmup|distill|finetune|quality|calibrate|evaluate|export|storage' \
                  '续训: bash run_local.sh resume 阶段 [--batch-size 16]' \
                  '显存测试: bash run_local.sh check pretrain --batch-size 16' \
                  '查看: bash run_local.sh logs [阶段] [--once] 或 bash run_local.sh progress 阶段' \
                  '预测: bash run_local.sh predict 照片路径'
}

action="${1:-help}"
if [[ "$action" == help || "$action" == --help ]]; then usage; exit 0; fi
shift
if [[ ! -x "$python" ]]; then
    printf '%s\n' '找不到现有 WSL 学生环境。请检查本地教师标注/.venv/bin/python。' >&2
    exit 1
fi

run() { "$python" -u -B "$@"; }
require_index() {
    if [[ ! -f work/data/index.sqlite ]]; then
        printf '%s\n' '本机训练快照尚未建立。先执行 bash run_local.sh prepare。' >&2
        return 1
    fi
}

gpu_guard() {
    # Share the source workspace GPU lock with the local teacher launcher.
    local source_work
    source_work="$(run -c 'import json,sys; from pathlib import Path; r=Path(sys.argv[1]); print((r/json.loads((r/"config.json").read_text(encoding="utf-8-sig")).get("workspace","work")).resolve())' "$teacher_root")"
    mkdir -p "$source_work/locks"
    exec {gpu_fd}>>"$source_work/locks/gpu.lock"
    if ! flock -n "$gpu_fd"; then
        printf '%s\n' '本机教师标注或另一个本机训练入口正在使用同一显卡。请等该任务结束。' >&2
        return 1
    fi
}

checkpoint_guard() {
    run - "$@" <<'PY'
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, 'code')
from pose69train.batching import FLASH_IMAGE_STAGES, flash_accumulation, valid_flash_batch

stage, parent, resume = sys.argv[1:4]
options = argparse.ArgumentParser(prog='run_local.sh ' + stage)
options.add_argument('--batch-size', type=int)
requested = options.parse_args(sys.argv[4:]).batch_size
if requested is not None and stage not in FLASH_IMAGE_STAGES:
    options.error('该阶段使用原配置中的特征批次。')
root = Path('work/artifacts/flash')
last = root/'resume/last.json'
weights = last.with_suffix('.pt')
if last.is_file() != weights.is_file():
    raise SystemExit('本机恢复文件不成对。请保留现有文件，按第16节检查 last.pt 和 last.json。')
if last.is_file():
    receipt = json.loads(last.read_text(encoding='utf-8'))
    saved_stage = receipt['stage']
    if saved_stage == stage and resume == 'no':
        raise SystemExit('本机已有同阶段断点。请执行 bash run_local.sh resume '+stage)
    if saved_stage != stage and resume == 'yes':
        raise SystemExit('本机滚动断点所属阶段为 '+saved_stage+'，请先核对所选阶段。')
elif resume == 'yes':
    raise SystemExit('找不到本机恢复点。')
if parent and resume == 'no':
    best = root/'stages'/parent/'best.json'
    if not best.is_file() or not best.with_name('best.safetensors').is_file() or not json.loads(best.read_text(encoding='utf-8')).get('training_complete'):
        raise SystemExit('先在本机训练目录完成前一阶段 '+parent+'。')
if stage in FLASH_IMAGE_STAGES:
    batch = requested
    if batch is None and resume == 'yes':
        run_id = receipt['run']
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}_flash_' + re.escape(stage) + r'_\d+', run_id):
            raise SystemExit('本机检查点的运行编号无效。')
        settings = Path('work/runs/flash') / run_id / 'run.json'
        if not settings.is_file():
            raise SystemExit('缺少检查点对应的训练设置 run.json。请恢复该次运行记录。')
        saved_plan = json.loads(settings.read_text(encoding='utf-8'))['params']
        if not valid_flash_batch(saved_plan):
            raise SystemExit('已保存的等效批次和正式 flash 的 64 人体设置不同。')
        batch = saved_plan['batch_size']
    if batch is None:
        batch = json.loads(Path('config.json').read_text(encoding='utf-8-sig'))['models']['flash']['batch_size']
    try:
        print(batch, flash_accumulation(batch))
    except ValueError as error:
        options.error(str(error))
PY
}

train_stage() {
    local stage="$1" resume="$2" epochs parent plan batch accumulate
    shift 2
    case "$stage" in
        pretrain) epochs=50; parent='' ;;
        warmup) epochs=5; parent=pretrain ;;
        distill) epochs=30; parent=warmup ;;
        finetune) epochs=20; parent=distill ;;
        quality) epochs=30; parent=finetune ;;
        *) usage; return 2 ;;
    esac
    require_index
    gpu_guard
    run cloud/full_training_check.py config >/dev/null
    plan="$(checkpoint_guard "$stage" "$parent" "$resume" "$@")"
    if [[ "$stage" == distill ]]; then run cloud/full_training_check.py teachers; fi
    local args=("$stage" --model flash --epochs "$epochs")
    if [[ -n "$plan" ]]; then
        read -r batch accumulate <<< "$plan"
        args+=(--batch-size "$batch" --grad-accum "$accumulate")
    fi
    if [[ -n "$parent" ]]; then args+=(--init "$parent"); fi
    if [[ "$resume" == yes ]]; then args+=(--resume); fi
    run train.py "${args[@]}"
    run cloud/full_training_check.py stage --model flash --stage "$stage"
}

case "$action" in
    prepare) exec "$python" -u -B prepare_data.py ;;
    ready)
        require_index
        run cloud/full_training_check.py config
        run cloud/full_training_check.py data
        run cloud/full_training_check.py teachers
        ;;
    check) gpu_guard; run check_gpu.py "$@" ;;
    pretrain|warmup|distill|finetune|quality) train_stage "$action" no "$@" ;;
    resume) stage="${1:?请指定需要续训的阶段}"; shift; train_stage "$stage" yes "$@" ;;
    calibrate)
        require_index; gpu_guard
        checkpoint_guard calibrate quality no
        run train.py calibrate --model flash --init quality --kind both --min-reference 100
        run cloud/full_training_check.py calibration --model flash
        ;;
    evaluate)
        require_index; gpu_guard
        run cloud/full_training_check.py calibration --model flash
        run train.py evaluate --model flash --init quality --split test
        run cloud/full_training_check.py evaluation --model flash
        ;;
    export)
        require_index
        run cloud/full_training_check.py evaluation --model flash
        exec "$python" -u -B train.py export --model flash --init quality
        ;;
    predict)
        require_index; gpu_guard
        image="${1:?请指定本机照片的 WSL 路径}"
        shift
        run train.py predict --model flash --init quality --image "$image" "$@"
        ;;
    storage) exec "$python" -u -B train.py storage ;;
    logs)
        args=(--model flash)
        if [[ $# -gt 0 && "$1" != --* ]]; then args+=(--stage "$1"); shift; fi
        exec "$python" -u -B watch_training.py "${args[@]}" "$@"
        ;;
    progress)
        exec "$python" -u -B cloud/full_training_check.py progress --model flash --stage "${1:-pretrain}"
        ;;
    *) usage; exit 2 ;;
esac
