"""用户协议。只有人在终端里亲自同意才算数；LLM 没有任何工具可以代为同意。"""
from __future__ import annotations
import datetime
import hashlib
import json
import sys

from .config import ROOT

TERMS = ROOT / '用户协议.md'
RECORD = ROOT / 'consent.json'


class ConsentRequired(RuntimeError):
    pass


def terms_hash():
    return hashlib.sha256(TERMS.read_text(encoding='utf-8').replace('\r\n', '\n').encode()).hexdigest()


def given():
    """协议内容改动后，需要重新同意。"""
    return RECORD.is_file() and json.loads(RECORD.read_text(encoding='utf-8')).get('terms_sha256') == terms_hash()


def require():
    if not given():
        raise ConsentRequired('用户还没有同意用户协议，不能读取或发送照片。请用户本人在终端运行 consent 命令，阅读并同意后再试。')


def ask():
    print(TERMS.read_text(encoding='utf-8'))
    if given():
        print('你已经同意过这份协议。'); return True
    if not sys.stdin.isatty():
        raise SystemExit('请在终端里亲自运行这个命令。')
    if not record(input('同意请输入“同意”两个字，其他输入视为不同意：')):
        print('没有记录同意，照片分析不可用。'); return False
    print('已记录。以后想撤回，删除 consent.json 即可。')
    return True


def record(typed):
    """本人亲手输入“同意”才记录（终端或桌面端的输入框）；LLM 和 MCP 工具都不会调用它。"""
    if str(typed).strip() != '同意':
        return False
    RECORD.write_text(json.dumps({'terms_sha256': terms_hash(), 'date': datetime.date.today().isoformat()}), encoding='utf-8')
    return True
