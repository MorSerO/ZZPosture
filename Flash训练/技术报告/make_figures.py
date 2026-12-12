"""Figures for the Flash technical report. Reads only saved logs and evaluation results; runs no model.

Run with any Python that has numpy, matplotlib and Pillow, from any folder:
    python make_figures.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from PIL import Image

HERE = Path(__file__).resolve().parent
FLASH = HERE.parent
PROJECT = FLASH.parent
OUT = HERE / 'figures'; OUT.mkdir(exist_ok=True)

plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8,
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919',
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
INK, INK2, GRID, MUTED = '#191919', '#666666', '#e6e6e6', '#9a9a9a'
S1, S2, S3 = '#257de0', '#f47230', '#00b894'      # validated categorical slots 1-3 (light surface)


def clean(ax, grid_axis='y'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


# ---------- Figure 1: architecture ----------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 5.2)); ax.set_xlim(0, 128); ax.set_ylim(0, 48); ax.axis('off')

    def box(x, y, w, h, title, sub, fill='#eef4fc', edge=S1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fill, ec=edge, lw=1.2))
        ax.text(x + w / 2, y + h * 0.74, title, ha='center', va='center', fontsize=10, fontweight='bold', color=INK)
        ax.text(x + w / 2, y + h * 0.36, sub, ha='center', va='center', fontsize=7.8, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.1, shrinkA=0, shrinkB=0))

    w, gap = 18.5, 2.8; xs = [1 + i * (w + gap) for i in range(6)]
    y, h = 27, 14
    box(xs[0], y, w, h, '人体裁剪', '384×288×3\n人体框扩大 1.25 倍', '#f5f5f5', MUTED)
    box(xs[1], y, w, h, '图块嵌入', '16×16 卷积，步长 16\n432 个图块 × 768 维\n+ 正余弦位置编码')
    box(xs[2], y, w, h, 'ViT-B 编码器 ×12', '768 维 · 12 头 · MLP 3072\n预归一化 · drop path 0.2\nMAE 预训练初始化')
    box(xs[3], y, w, h, '热图头', '反卷积 4×4/2 → 48×36\n反卷积 4×4/2 → 96×72\n1×1 卷积 → 69 通道', '#fff3ec', S2)
    box(xs[4], y, w, h, 'DARK 解码', '高斯平滑 + 对数热图\n二阶展开求亚像素峰\n翻转测试取平均', '#fff3ec', S2)
    box(xs[5], y, w, h, '69 点坐标', '身体 17 · 足 6\n面部 38 · GPA 躯干 8\n（原图像素坐标）', '#f5f5f5', MUTED)
    for i in range(5):
        arrow(xs[i] + w + 0.5, y + h / 2, xs[i + 1] - 0.5, y + h / 2)
    y2, h2 = 3, 14
    box(xs[3], y2, w, h2, '每点特征', '热图加权头部特征 256 维\n+ 9 个诊断量\n（峰值、熵、翻转差距等）', '#e9f8f4', S3)
    box(xs[4], y2, w, h2, '质量头', '误差均值 / 中位 / 95% 分位\n+ 容差内 logit\n温度缩放 · conformal 校准', '#e9f8f4', S3)
    box(xs[5], y2, w, h2, '置信度输出', '每点：容差内概率\n每点：95% 半径（px）\n体态量：95% 范围', '#e9f8f4', S3)
    arrow(xs[3] + w / 2, y - 0.6, xs[3] + w / 2, y2 + h2 + 0.6)
    for i in (3, 4):
        arrow(xs[i] + w + 0.5, y2 + h2 / 2, xs[i + 1] - 0.5, y2 + h2 / 2)
    ax.text(1, 10, '定位网络共 90,191,429 个参数：\n编码器 85.6M · 位置编码 0.33M · 热图头 4.2M\n\n置信度部分（下排）在定位训练结束后\n冻结定位网络单独训练，不改变坐标', fontsize=8.6, color=INK2, va='center', linespacing=1.5)
    ax.set_title('图 1  Flash 的整体结构（上排：定位；下排：置信度）', loc='left')
    fig.savefig(OUT / 'fig1_architecture.png'); plt.close(fig)


# ---------- Figure 2: training curve ----------
def epochs_from_logs():
    val, lr = {}, {}
    for run in sorted((FLASH / 'work' / 'runs').iterdir()):
        for line in (run / 'train.log').read_text(encoding='utf-8').splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get('event') == 'Validation':
                val[j['epoch']] = j
            elif j.get('event') == 'Training':
                if j['epoch'] not in lr or j['step'] > lr[j['epoch']][0]:
                    lr[j['epoch']] = (j['step'], j['lr'])
    e = sorted(val)
    return e, val, {k: v[1] for k, v in lr.items()}


def fig_training():
    e, val, lr = epochs_from_logs()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={'height_ratios': [3, 1.2], 'hspace': 0.12})
    for key, name, color in (('foot', '足 6', S2), ('pck05', '全 69 点', S1), ('body', '身体 17', S3)):
        y = [val[k][key] for k in e]
        a.plot(e, y, color=color, lw=2, marker='o', ms=3.5)
        a.text(e[-1] + 0.5, y[-1], f'{name} {y[-1]:.2f}', color=INK, va='center', fontsize=9)
    a.set_ylabel('验证集 PCK@0.05（%）'); a.set_ylim(82, 96); clean(a)
    a.set_title('图 2  各轮验证成绩（6,202 人，EMA 权重，翻转测试）与学习率', loc='left')
    b.plot(sorted(lr), [lr[k] * 1e4 for k in sorted(lr)], color=MUTED, lw=2)
    b.set_ylabel('学习率（×1e-4）'); b.set_xlabel('轮次'); clean(b); b.set_ylim(0, 1.7)
    a.set_xlim(-0.5, 33.5)
    fig.savefig(OUT / 'fig2_training.png'); plt.close(fig)


# ---------- Figure 3: comparison with the teachers ----------
NAMES = {'flash': 'Flash（本文）· 90M', 'vitpose-plus-h-133': 'ViTPose++-H · 637M', 'vitpose-plus-l-133': 'ViTPose++-L · 309M',
         'sapiens2-5b': 'Sapiens2-5B · 5120M', 'rtmw-l-384': 'RTMW-L384 · 57M', 'vitpose-plus-b-133': 'ViTPose++-B · 90M',
         'rtmw-l-256': 'RTMW-L256 · 57M', 'vitpose-plus-s-133': 'ViTPose++-S · 24M', 'dwpose-l-384': 'DWPose-L384 · 34M',
         'dwpose-m-256': 'DWPose-M256 · 18M'}


def fig_teachers():
    r = json.loads((FLASH / 'work' / 'reports' / 'compare_detail.json').read_text(encoding='utf-8'))['pck']
    order = sorted(NAMES, key=lambda m: r[m]['body17']['pck05'])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    for ax, (g, title) in zip(axes, (('all61', '全 61 点'), ('body17', '身体 17 点'), ('foot6', '足 6 点'))):
        for i, m in enumerate(order):
            if g not in r[m]:
                ax.text(0.02, i, '无该部位', transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=MUTED); continue
            v = r[m][g]; lo, hi = v['ci95']; c = S1 if m == 'flash' else MUTED
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round')
            ax.plot(v['pck05'], i, 'o', color=c, ms=7 if m == 'flash' else 5.5, mec='white', mew=1.2)
            if m == 'flash':
                ax.text(hi + 0.15, i, f"{v['pck05']:.2f}", va='center', fontsize=8.5, color=INK, fontweight='bold')
        ax.set_title(title, loc='left'); clean(ax, 'x'); ax.set_xlabel('PCK@0.05（%），线段为 95% 区间')
    axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([NAMES[m] for m in order])
    for lab in axes[0].get_yticklabels():
        if lab.get_text().startswith('Flash'):
            lab.set_color(S1); lab.set_fontweight('bold')
    fig.suptitle('图 3  133 点固定测试集（1,000 图 / 2,803 人，不翻转）上与各教师模型的对比', x=0.01, ha='left', fontweight='bold', fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / 'fig3_teachers.png'); plt.close(fig)


# ---------- Figure 4: qualitative example ----------
def fig_example():
    j = json.loads((OUT / 'example_042102.json').read_text(encoding='utf-8'))
    img = Image.open(PROJECT / '133点模型测试/数据/COCO-WholeBody/subsets/coco_wholebody_val1000_seed20261109_001/images/000000042102.jpg').convert('RGB')
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 7.2), gridspec_kw={'width_ratios': [1, 1.35]})
    a.imshow(img); a.axis('off')
    colors = {'C': S1, 'W': S2, 'F': S3, 'G': '#6a4ce2'}
    for p in j['points']:
        c = colors[p['id'][0]]
        if p['radius95_px']:
            a.add_patch(Circle((p['x'], p['y']), p['radius95_px'], fill=False, ec=c, lw=0.8, alpha=0.8))
        a.plot(p['x'], p['y'], 'o', color=c, ms=2.6 if p['id'][0] == 'F' else 3.6, mec='white', mew=0.4)
    a.set_title('图 4a  预测的 69 点与各点 95% 半径', loc='left', fontsize=10)
    for k, (lab, c) in enumerate((('身体', S1), ('足', S2), ('面部', S3), ('GPA 躯干（无置信度）', '#6a4ce2'))):
        a.text(0.02, -0.03 - k * 0.035, '●  ' + lab, color=c, transform=a.transAxes, fontsize=8.5, va='top')
    keep = [('eye_line', '眼线倾角'), ('shoulder_line', '肩线倾角'), ('hip_line', '髋线倾角'), ('shoulder_vs_hip_line', '肩线—髋线夹角'),
            ('head_offset', '头相对肩中点侧偏'), ('trunk_shift', '躯干侧移'), ('knee_left', '左膝角'), ('knee_right', '右膝角'),
            ('leg_length_diff', '左右腿投影长度差'), ('heel_stance_ratio', '足跟间距 / 髋宽')]
    ms = {m['measure']: m for m in j['measures']}
    rows = []
    for key, name in keep:
        m = ms[key]; v, h = m['value'], m['halfwidth95']
        if key in ('shoulder_line', 'hip_line', 'eye_line'):      # show tilt from horizontal
            v = (v + 90) % 180 - 90
        unit = '°' if m['unit'] == 'deg' else ''
        fmt = '{:.1f}' if m['unit'] == 'deg' else '{:.3f}'
        rows.append((name, (fmt.format(v) + unit), ('± ' + fmt.format(h) + unit)))
    b.axis('off'); b.set_title('图 4b  该照片的部分体态量与 95% 范围', loc='left', fontsize=10)
    t = b.table(cellText=rows, colLabels=['体态量', '预测值', '95% 范围'], loc='upper left', cellLoc='left', colLoc='left',
                colWidths=[0.5, 0.22, 0.25], bbox=[0, 0.30, 1, 0.66])
    t.auto_set_font_size(False); t.set_fontsize(9)
    for (rr, cc), cell in t.get_celld().items():
        cell.set_edgecolor(GRID); cell.set_linewidth(0.6)
        if rr == 0:
            cell.set_text_props(fontweight='bold', color=INK); cell.set_facecolor('#f5f5f5')
    b.text(0, 0.24, '倾角为相对图像水平线的角度，正负号只表示方向。\n范围由各点 95% 半径传播得到，并在 COCO 校准集上逐项校准；\n它表示与人工标注的差距，不是临床测量误差。\n图片来自 COCO-WholeBody 验证集（固定测试子集）。',
           transform=b.transAxes, fontsize=8.5, color=INK2, va='top', linespacing=1.5)
    fig.tight_layout(); fig.savefig(OUT / 'fig4_example.png'); plt.close(fig)


# ---------- Figure 5: posture-measure ranges ----------
LABEL = {'shoulder_line': '肩线倾角', 'hip_line': '髋线倾角', 'shoulder_vs_hip_line': '肩线—髋线夹角', 'trunk_axis': '躯干方向',
         'knee_left': '左膝角', 'knee_right': '右膝角', 'trunk_thigh_left': '左躯干—大腿夹角', 'trunk_thigh_right': '右躯干—大腿夹角',
         'shank_foot_left': '左小腿—足夹角', 'shank_foot_right': '右小腿—足夹角', 'elbow_left': '左肘角', 'elbow_right': '右肘角',
         'ear_shoulder_left': '左耳—肩方向', 'ear_shoulder_right': '右耳—肩方向', 'eye_line': '眼线倾角', 'mouth_line': '口线倾角'}


def fig_measures():
    r = json.loads((FLASH / 'work' / 'reports' / 'measure_eval_test.json').read_text(encoding='utf-8'))['measures']
    rows = [m for m in r if m['measure'] in LABEL and 'coverage' in m]
    rows.sort(key=lambda m: m['constant_halfwidth'])
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    for i, m in enumerate(rows):
        ax.plot([m['median_halfwidth'], m['constant_halfwidth']], [i, i], color=GRID, lw=3, solid_capstyle='round', zorder=1)
        ax.plot(m['constant_halfwidth'], i, 'o', mfc='white', mec=MUTED, mew=1.6, ms=7, zorder=2)
        ax.plot(m['mean_halfwidth'], i, 'o', color=S1, ms=7, mec='white', mew=1, zorder=3)
        ax.plot(m['median_halfwidth'], i, 'D', color=S3, ms=5.5, mec='white', mew=1, zorder=3)
        ax.text(max(m['constant_halfwidth'], m['mean_halfwidth']) + 1, i, f"覆盖 {m['coverage'] * 100:.1f}%", va='center', fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([LABEL[m['measure']] for m in rows])
    ax.set_xlabel('95% 范围的半宽（度）'); clean(ax, 'x'); ax.set_xlim(0, 58)
    ax.plot([], [], 'o', mfc='white', mec=MUTED, mew=1.6, label='固定范围（对照）')
    ax.plot([], [], 'o', color=S1, label='本文：平均半宽')
    ax.plot([], [], 'D', color=S3, label='本文：中位半宽')
    ax.legend(loc='lower right', frameon=False, fontsize=8.5)
    ax.set_title('图 5  角度类体态量的 95% 范围（测试集 3,000 人，覆盖率均为实测）', loc='left')
    fig.savefig(OUT / 'fig5_measure_ranges.png'); plt.close(fig)


if __name__ == '__main__':
    fig_architecture(); fig_training(); fig_teachers(); fig_example(); fig_measures()
    print('saved to', OUT)
