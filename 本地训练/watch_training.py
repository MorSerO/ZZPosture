"""Follow the current Pose69 run and its step history without changing it."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
RUN_NAME = re.compile(r'(\d{4}-\d{2}-\d{2})_(flash|max)_([a-z]+)_(\d+)')
FINISHED = {'complete', 'failed', 'paused', 'stopped_at_update_limit', 'probe_only'}
BUSY_ERROR = 'Another process owns this workspace operation'


def load(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def run_state(run):
    failure = load(run / 'failure.json')
    if failure:
        return 'failed', failure
    state = load(run / 'state.json').get('state') or load(run / 'summary.json').get('state')
    return state or 'starting', {}


def run_match(path, directory, model, stage):
    name = RUN_NAME.fullmatch(path.name)
    return (name and name[2] == model and (stage is None or name[3] == stage)
            and path.parent == directory and not path.is_symlink() and path.is_dir())


def sort_key(path):
    match = RUN_NAME.fullmatch(path.name)
    return match[1], int(match[4]), path.name


def rejected_launch(path):
    return load(path / 'failure.json').get('message') == BUSY_ERROR


def live_runs(directory, model, stage):
    """Use workers visible to this account, even when a failed launch replaced the pointer."""
    proc = Path('/proc')
    if sys.platform != 'linux' or not proc.is_dir():
        return []
    found = set()
    try:
        with os.scandir(proc) as entries:
            for entry in entries:
                if not entry.name.isascii() or not entry.name.isdigit():
                    continue
                try:
                    args = (Path(entry.path) / 'cmdline').read_bytes()
                except OSError:
                    continue
                if b'\x00pose69train\x00_worker\x00' not in args:
                    continue
                parts = args.split(b'\x00')
                if b'--run-dir' not in parts:
                    continue
                item = parts.index(b'--run-dir') + 1
                if item >= len(parts) or not parts[item]:
                    continue
                run = Path(os.fsdecode(parts[item]))
                if not run_match(run, directory, model, stage) or run_state(run)[0] in FINISHED:
                    continue
                request = load(run / 'request.json').get('args', {})
                if (not isinstance(request, dict) or request.get('model') != model
                        or request.get('command') != RUN_NAME.fullmatch(run.name)[3] or request.get('tiny')):
                    continue
                found.add(run)
    except OSError:
        return []
    return sorted(found, key=lambda p: (not (p / 'run.json').is_file(), sort_key(p)))


def choose_run(work, model, stage):
    directory = work / 'runs' / model
    if (directory.is_symlink() or not directory.is_dir()
            or directory.resolve() != directory):
        return None, 'waiting'
    active = live_runs(directory, model, stage)
    if active:
        return active[0], 'live_worker'
    if stage is None:
        # With no stage filter, the launcher pointer resolves ambiguity between stage names.
        value = load(work / ('latest_' + model + '.json')).get('run')
        if isinstance(value, str):
            pointer = work / value
            if run_match(pointer, directory, model, stage) and not rejected_launch(pointer):
                return pointer, 'launcher_pointer'
    # Per-stage run numbers sort numerically. Consult that stage even if the pointer now names a check.
    candidates = sorted((run for run in directory.iterdir() if run_match(run, directory, model, stage)),
                        key=sort_key, reverse=True)
    if candidates and rejected_launch(candidates[0]):
        previous = next((run for run in candidates[1:] if not rejected_launch(run)), None)
        if previous and (previous / 'run.json').is_file():
            return previous, 'stage_record'
    return (candidates[0], 'stage_record') if candidates else (None, 'waiting')


class Cursor:
    def __init__(self, path, lines):
        self.path = path
        self.lines = lines
        self.identity = None
        self.offset = 0

    def poll(self):
        try:
            with self.path.open('rb') as stream:
                info = os.fstat(stream.fileno())
                identity = (info.st_dev, info.st_ino)
                first = identity != self.identity or info.st_size < self.offset
                if first:
                    self.identity = identity
                    self.offset = max(0, info.st_size - 65536)
                stream.seek(self.offset)
                block = stream.read(256 * 1024)
                end = block.rfind(b'\n') + 1
                if not end:
                    return []
                lines = block[:end].splitlines()
                if first and self.offset:
                    lines = lines[1:]
                self.offset += end
                return [raw.decode('utf-8', 'replace') for raw in (lines[-self.lines:] if first else lines)]
        except FileNotFoundError:
            self.identity, self.offset = None, 0
            return []


def say(message):
    print(message, flush=True)


def watch(work, model, stage, once, interval, heartbeat):
    selected = None
    status = None
    cursors = []
    latest_output = time.monotonic()
    say(f'查看 {model}' + (f' / {stage}' if stage else '') + ' 的过程日志和逐步记录。')
    while True:
        run, origin = choose_run(work, model, stage)
        if run != selected:
            selected, status = run, None
            cursors = [(kind, Cursor(run / name, count)) for kind, name, count in
                       [('过程', 'process.log', 20), ('逐步', 'history.jsonl', 5)]] if run else []
            if run:
                say(f'切换到 {run.name}')
            latest_output = time.monotonic()
        if run:
            state, failure = run_state(run)
            summary = (state, origin, failure.get('message'), failure.get('worker_exit_code'))
            if summary != status:
                detail = '已识别运行中的进程' if origin == 'live_worker' else '正在查看工作区记录'
                if state == 'running' and origin != 'live_worker':
                    detail += '，此终端未识别到对应进程'
                say(f'状态 {state} | {detail}')
                if failure:
                    detail = failure.get('message') or failure.get('worker_exit_code') or failure.get('type')
                    if detail is not None:
                        say(f'训练错误 {detail}')
                elif state not in FINISHED and not (run / 'history.jsonl').is_file():
                    say('等待逐步记录生成。现在可以查看进程启动信息。')
                status = summary
                latest_output = time.monotonic()
            for kind, cursor in cursors:
                for line in cursor.poll():
                    if line:
                        say(f'[{kind}] {line}')
                        latest_output = time.monotonic()
        elif status != ('waiting',):
            say('等待匹配的训练运行创建。')
            status = ('waiting',)
            latest_output = time.monotonic()
        if once:
            return
        if time.monotonic() - latest_output >= heartbeat:
            if not run:
                say('等待匹配的训练运行创建。')
            elif state in FINISHED:
                say('该次运行已退出，等待新的运行。')
            elif not (run / 'history.jsonl').is_file():
                say('等待逐步记录生成。进程启动和错误会先出现在过程日志。')
            else:
                say('暂时没有新增日志，继续观察该次运行。')
            latest_output = time.monotonic()
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--model', choices=['flash', 'max'], default='flash')
    parser.add_argument('--stage', choices=['pretrain', 'warmup', 'distill', 'finetune', 'quality',
                                           'calibrate', 'evaluate', 'predict', 'check', 'export', 'bundle'])
    parser.add_argument('--once', action='store_true', help='Print the current state and recent lines, then exit.')
    parser.add_argument('--interval', type=float, default=1.0, help='Polling interval in seconds.')
    parser.add_argument('--heartbeat', type=float, default=15.0, help='Seconds of silence before a status message.')
    args = parser.parse_args()
    if not (.1 <= args.interval <= 60 and .1 <= args.heartbeat <= 3600):
        parser.error('Polling interval or heartbeat is out of range.')
    try:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        work = (ROOT / config.get('workspace', 'work')).resolve()
        watch(work, args.model, args.stage, args.once, args.interval, args.heartbeat)
    except KeyboardInterrupt:
        say('已停止查看。')
    except (OSError, ValueError, AttributeError, TypeError) as error:
        print('查看日志失败', error, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
