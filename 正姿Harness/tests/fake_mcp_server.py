"""测试用：和正式服务相同的代码，只把模型换成假的。"""
import os

from helpers import FakeEngine, config
from posture_harness import consent, mcp_server

if os.environ.get('TEST_AGREED'):
    consent.require = lambda: None
else:
    consent.given = lambda: False
mcp_server.Engine = lambda cfg: FakeEngine(cfg, points={'C5': (250, 150)})
cfg = config(); cfg['photos'] = os.environ['TEST_PHOTOS']
mcp_server.serve(cfg)
