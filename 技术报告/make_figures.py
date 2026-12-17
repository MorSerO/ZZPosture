"""生成技术报告的系统结构图（fig_system.png）。只画框和箭头，不读任何照片或模型。

运行：在 WSL 里用正姿Harness 的环境
    .venv/bin/python -B 技术报告/make_figures.py
字体取 Windows 自带的微软雅黑。
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = '/mnt/c/Windows/Fonts/msyh.ttc'
BOLD = '/mnt/c/Windows/Fonts/msyhbd.ttc'
W, H = 2000, 980
BG, INK, MUTED = (255, 255, 255), (30, 36, 44), (100, 110, 122)
TEAL, BLUE, AMBER, GREY = (42, 168, 141), (70, 120, 200), (214, 140, 30), (150, 158, 170)

img = Image.new('RGB', (W, H), BG); d = ImageDraw.Draw(img)
f_title = ImageFont.truetype(BOLD, 34); f_box = ImageFont.truetype(BOLD, 26); f_small = ImageFont.truetype(FONT, 21); f_tag = ImageFont.truetype(BOLD, 22)


def box(x, y, w, h, title, lines, color, fill=None):
    d.rounded_rectangle([x, y, x + w, y + h], radius=18, outline=color, width=4, fill=fill or (248, 250, 252))
    d.text((x + 22, y + 16), title, font=f_box, fill=color)
    for i, line in enumerate(lines):
        d.text((x + 22, y + 60 + i * 31), line, font=f_small, fill=INK)
    return (x, y, w, h)


def arrow(a, b, color=GREY, label=None, width=5):
    d.line([a, b], fill=color, width=width)
    import math
    ang = math.atan2(b[1] - a[1], b[0] - a[0]); s = 18
    p1 = (b[0] - s * math.cos(ang - .45), b[1] - s * math.sin(ang - .45)); p2 = (b[0] - s * math.cos(ang + .45), b[1] - s * math.sin(ang + .45))
    d.polygon([b, p1, p2], fill=color)
    if label:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        tw = d.textlength(label, font=f_small); d.rectangle([mx - tw / 2 - 6, my - 16, mx + tw / 2 + 6, my + 14], fill=BG)
        d.text((mx - tw / 2, my - 15), label, font=f_small, fill=MUTED)


d.text((60, 36), '正姿系统结构：模型和程序负责测量与判断，LLM 负责看图和表达，程序检查 LLM 的每一步', font=f_title, fill=INK)

# 第一行：测量链
y1 = 140
b_photo = box(60, y1, 250, 230, '照片', ['站立照为主', '坐、走、跑也可', '只取像素'], GREY)
b_det = box(380, y1, 300, 230, '找人', ['Faster R-CNN', 'MobileNetV3', '框不全时自动扩大'], GREY)
b_flash = box(750, y1, 380, 230, 'Flash（自训练）', ['ViT-B/16，9019 万参数', '69 个点 + 逐点置信度', '头肩放大再测一遍', '测试集 PCK@0.05 95.05%'], TEAL, (236, 250, 246))
b_meas = box(1200, y1, 340, 230, '体态量', ['37 项几何量', '95% / 80% / 50% 范围', '联合不确定度'], TEAL, (236, 250, 246))
b_check = box(1610, y1, 330, 230, '检查与知识库', ['从头到脚检查单', '20 个练习、建议库', '程序定结论和把握'], TEAL, (236, 250, 246))
for a, b in ((b_photo, b_det), (b_det, b_flash), (b_flash, b_meas), (b_meas, b_check)):
    arrow((a[0] + a[2] + 6, a[1] + a[3] / 2), (b[0] - 8, b[1] + b[3] / 2))

# 第二行：Harness 与 LLM
y2 = 500
b_h = box(560, y2, 780, 330, 'Harness（工具 + 规则 + 检查）', [
    '10 个工具：看照片、读图、判断场景、检查、测量、',
    '查误差来源、作废点、放大看、查资料、提交报告',
    '核对：场景与几何线索、朝向、贴边的点、读图与姿势',
    '报告检查：数字只能用占位符，建议要有依据，',
    '写原因前须放大看过，拦截疾病诊断；5 次不合格用模板',
    '用户协议必须本人同意；密钥不落盘'], BLUE, (240, 245, 253))
b_api = box(60, y2, 420, 150, 'API 接入（用户自己的密钥）', ['Claude、DeepSeek 等兼容接口', '或本机模型'], AMBER, (253, 247, 236))
b_mcp = box(60, y2 + 180, 420, 150, 'MCP 接入（客户端自带 LLM）', ['stdio，或桌面端的 HTTP', 'Claude Code、Cursor 等'], AMBER, (253, 247, 236))
b_rep = box(1520, y2, 420, 150, '报告', ['数字由程序填入', '总体 → 从头到脚 → 这样练'], TEAL, (236, 250, 246))
b_desk = box(1520, y2 + 180, 420, 150, '桌面端', ['实时过程、历史回放', 'MCP 的 HTTP 接入'], GREY)
arrow((b_api[0] + b_api[2] + 6, b_api[1] + 75), (b_h[0] - 8, b_h[1] + 90), AMBER, '工具调用')
arrow((b_mcp[0] + b_mcp[2] + 6, b_mcp[1] + 75), (b_h[0] - 8, b_h[1] + 240), AMBER, '工具调用')
arrow((b_h[0] + b_h[2] + 6, b_rep[1] + 75), (b_rep[0] - 8, b_rep[1] + 75), TEAL, '通过检查')
arrow((b_h[0] + b_h[2] + 6, b_desk[1] + 75), (b_desk[0] - 8, b_desk[1] + 75), GREY, '每一步的事件')
# 测量链 → Harness
arrow((b_flash[0] + 190, b_flash[1] + b_flash[3] + 8), (b_h[0] + 260, b_h[1] - 10), TEAL)
arrow((b_check[0] + 120, b_check[1] + b_check[3] + 8), (b_h[0] + b_h[2] - 120, b_h[1] - 10), TEAL)

d.text((60, 880), '绿色：模型与程序给出的数字和结论（LLM 不能改）　蓝色：Harness 的规则和检查　橙色：用户自己接入的 LLM', font=f_small, fill=MUTED)
d.text((60, 920), '图中数字见正文对应小节；Flash 的结构细节见 Flash 技术报告图 1。', font=f_small, fill=MUTED)

img.save(HERE / 'figures' / 'fig_system.png', optimize=True)
print('saved', HERE / 'figures' / 'fig_system.png')
