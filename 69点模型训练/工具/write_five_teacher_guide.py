"""Replace the active guide with the five-family/full-image policy; keep old docs archived."""
from pathlib import Path
import json,collections,shutil
BASE=Path(__file__).resolve().parents[1];ROOT=BASE/'训练程序';LOCAL=BASE.parent/'本地教师标注'
def main():
    plan=json.loads((ROOT/'schemas/teacher_plan.json').read_text());assets=json.loads((ROOT/'schemas/teacher_assets.json').read_text())['teachers']
    primary=collections.Counter(p['primary_teacher'] for p in plan['points']);review=collections.Counter(p['review_teacher'] for p in plan['points'] if p['review_teacher'])
    lines=['# 本地与云端教师标注协作指南','','日期：2026-11-15。当前配方v0.3，程序补丁five-teacher-full-labels-001。',
        '', '**本轮改为每个家族一个版本，共5个教师。本机运行其中4个，Sapiens2-5B在云端。你已完成的DWPose-L384面部标签继续复用。**',
        '', '**直接复制命令：[第9节各教师完整命令](#9-各教师本地与云端完整命令)。** 本地命令在Windows PowerShell执行，云端命令在Bash执行。',
        '', '## 1. 当前5个教师','','| 教师ID | 输入高×宽 | 原生输出 | 主教师点数 | 跨家族复核点数 | 本机 |','| --- | --- | --- | ---: | ---: | --- |']
    for teacher in plan['active_teachers']:
        size='×'.join(map(str,assets[teacher]['input_hw']));native=308 if teacher=='sapiens2-5b' else 34 if teacher.startswith('metrabs-') else 133
        lines.append(f'| `{teacher}` | {size} | {native}点 | {primary[teacher]} | {review[teacher]} | '+('云端运行' if teacher=='sapiens2-5b' else '可运行')+' |')
    lines+=['','型号选择限定在本轮已有、核验过的候选：DWPose-L、RTMW-L384、ViTPose++-H、Sapiens2-5B、MeTRAbs-XL。旧RTMW-L256、ViTPose++-L、MeTRAbs-S/L退出活动配方，不再作为必跑模型。原权重/旧实验不删除。',
        '', '69点=身体17＋足6＋面38＋躯干/头颈8。面部38点保留DWPose及其原点位映射；躯干8点全部交给MeTRAbs-XL，同一家族不再额外跑S/L复核。其他点在保留的模型中使用原逐点结果筛选，跨家族复核可复用同一模型输出。新五教师组合尚未测得整体收益，不宣称超过旧组合。',
        '', '完整目标点表在`schemas/target69.json`，逐点主/复核分配在`schemas/teacher_plan.json`。没有独立复核来源的GPA8不伪造第二个教师。',
        '', '## 2. 图片标注不要求已有骨架或相机内参','',
        '教师标注的输入由流程读取图片及清单里现成的人体框，不要求输入关键点真值。已有真实相机内参时使用原值；没有时，MeTRAbs调用不传intrinsic_matrix，使用作者API默认55度视场角先验，仍输出二维GPA骨架。这里的骨架名称决定输出点的语义，不是对输入图片原有标注的要求。',
        '', '这次已删除“无内参就写空记录”的分支。每个在用教师都必须为完整331506个人体训练记录实际生成所分配的坐标；约120814张不同图片，同一图片可有多个人。没有内参不再导致跳过。损坏/不可达输入仍进入待补或真实失败，不用空坐标凑完成。',
        '', '相机来源另存teacher_camera_sources：provided_intrinsics或default_fov_prior（55度）。这是假设条件下的教师二维预测，不是人工真值，也不把估计相机条件下的3D尺度当真实测量。后续有真值的精调、误差监督与校准仍只使用真实参考。',
        '', '接口依据：[MeTRAbs API](https://github.com/isarandi/metrabs/blob/master/docs/API.md)。已用真实GPA图片的有/无内参路径和普通COCO图片无内参路径验证输出，不提供关节点真值给模型；这只验证功能，不代表新场景精度已通过。',
        '', '## 3. 本机目录与直接启动','',
        r'独立目录：`D:\Personal Documents\2026个人项目\本地教师标注`。已有ONNX和学生环境继续使用，MeTRAbs沿用现有WSL环境。不重新下载模型或图库。模型/GPA图片继续引用原实验目录，正式结果保存本目录work。',
        '', '助手替换本机程序后，直接双击保留的start_dwpose-l-384.cmd、start_rtmw-l-384.cmd、start_vitpose-plus-h-133.cmd或start_metrabs-xl-384.cmd。只选一个；DWPose已完整时无需重算。也可复制第9节的PowerShell命令。',
        '', '## 4. 即时保存、暂停、恢复与真实计数','',
        '协调入口每完成一次预测立即提交，SQLite FULL同步。pause_teacher.cmd请求安全暂停，等待TEACHER PAUSE CONFIRMED后再关闭；再次启动相同教师自动跳过有效坐标，不需要resume。正在进行的一次预测可能重算。日志查看用view_logs.cmd，退出查看器不会停止后台任务。',
        '', 'completed与valid_coordinate_records只累计已有真实坐标的记录；new_labels是本轮新预测，cached_labels是复用的有效预测。MeTRAbs另列provided_camera_labels与assumed_camera_labels。旧空记录绝不按缓存命中或已完成预测计数。输出有坐标仍是伪标签，不能据此宣称预测正确。',
        '', '## 5. 云端恢复环境与一次性升级','',
        '### 5.1 重新连接或重启后激活原环境','',
        '在云服务器原来包含train.py的pose69-training目录执行；默认位置可先运行cd ~/pose69-training。然后复制以下两句：','',
        '```bash\nconda activate "$PWD/.venv"\n.venv/bin/python --version\n```','',
        '应显示Python3.11。$PWD是当前项目目录；Conda前缀环境可能没有.venv/bin/activate，不因缺少该脚本重建环境。激活后按第9节选择同一个教师继续，已提交标签会复用。后续直接使用.venv/bin/python也可不激活。','',
        '### 5.2 首次升级五教师程序','',
        '先停止正在执行的旧任务。上传`pose69-five-teachers-full-labels.zip`到原train.py同层，在原目录执行：','',
        '```bash\nunzip -o pose69-five-teachers-full-labels.zip\n.venv/bin/python -B apply_five_teacher_fix.py\n```','',
        '看到FIVE TEACHER PATCH APPLIED; SELF-TEST PASSED或重复安装ALREADY后，按第9节选择教师。Conda前缀环境无需source activate，始终直接用.venv/bin/python；如需手动激活，在原项目目录执行conda activate "$PWD/.venv"。不重新建环境或样本索引。',
        '', '升级会先将旧配方不兼容/退役的教师结果完整归档到work/migrations/five-teacher-001_编号/legacy_teacher_bank.sqlite，验证行数与DWPose字节摘要后才从活动库移出。DWPose原映射与已有坐标逐字节保留；其他未完成旧配方结果有原件归档，新配方需重新生成完整目标列。不要把旧空行当成可用伪标签导入。',
        '', '本机已由助手替换时，不要重复安装云端包。原work/data/index.sqlite、原始图像、教师权重、已有学生文件均不清空。旧日志/源码备份留存。若已有学生阶段，教师配方与源码已改变，不强行跨版本resume。',
        '', '## 6. 本地与云端标签协作','',
        '按教师分工，例如云端负责已完成的DWPose和5B，本机完成其他3个教师。两边可同时跑不同教师，各写自己的数据库；同一教师接力时先导入对方已有标签，避免重复计算后浮点数冲突。',
        '', '每个教师导出/导入命令已在第9节固定好ID和路径。先暂停该侧并确认退出，再导出outgoing里的教师.pose69.sqlite及同名.sqlite.json两个文件；两者一起传到接收端work/exchange/incoming后再导入。',
        '', '合并核对文件SHA、全部样本/划分/框/真值/内参、原图SHA、点位映射和模型版本；相同坐标去重，冲突整次回滚。新MeTRAbs包必须包含无内参假设来源，不接收旧空标记来凑完整。旧DWPose包在映射/数据身份一致时仍可使用。',
        '', '转交来源与实际源码快照留档。每个教师的teacher_complete:true只在全部人体记录均有有效坐标时成立，不等同某一次部分导入state:complete。所有5教师完整后再冻结标签库开始学生训练。',
        '', '**本地任务每条写本机磁盘，云端任务每条写云盘；云端结果导出下载后才是本机备份，不自动实时回传。** 复制数据库前暂停，保留整个data目录及可能存在的WAL，不只热复制主sqlite。',
        '', '## 7. 保存路径','',
        '| 路径 | 内容 |','| --- | --- |','| work/data/index.sqlite | 活动标签、样本与相机假设来源 |','| work/runs/shared | 实际标注/暂停/导入导出的日志和源码快照 |',
        '| work/migrations | 旧配方数据原件与迁移摘要，保留 |','| work/exchange/incoming、outgoing | 接收/发送的标签包及SHA |','| work/artifacts/flash、max | 学生best、滚动last与校准 |',
        '', '## 8. 学生训练','',
        '仍使用原完整flash/max同族模型、分阶段50/5/30/20/30轮和全量验证。模型参数、输入分辨率及样本清单不因本次修复改变；教师bank改为5个且必须全图真实预测。完整操作见69点模型训练/完整训练操作手册.md。',
        '', '本机学生环境与完整flash一次合成GPU更新已验收，正式batch8/长程训练仍需实际检查，max优先云端。教师标签逐条保存与学生滚动checkpoint是不同机制。',
        '', 'GPA8伪标签现在可以覆盖无标注图片，但这不会凭空生成误差训练/校准所需的真实参考；此前独立GPA8质量/校准数据尚未补齐的边界继续保留。','']
    guide=BASE/'本地与云端教师标注协作指南.md';guide.write_text('\n'.join(lines),encoding='utf-8')
    manual=BASE/'完整训练操作手册.md';body=manual.read_text(encoding='utf-8')
    start=body.index('## 8.');end=body.index('## 10.',start)
    replacement='''## 8. 当前教师配方v0.3\n\n日期：2026-11-15。当前只使用DWPose-L384、RTMW-L384、ViTPose++-H133、Sapiens2-5B、MeTRAbs-XL384，每个家族一个版本。69点语义和原样本划分不变，DWPose面部38点原缓存保留。完整列表与逐模型复制命令见《本地与云端教师标注协作指南》。\n\nMeTRAbs不再跳过无内参图片：有内参用原值，无内参省略API参数并按默认55度视场角推理，保存二维骨架和假设来源。每教师均需为完整331506人体记录生成所分配坐标。原只计算3万GPA、其他写空标记的做法已废弃。\n\n## 9. 教师环境与全图标注\n\n已有环境无需重装。新服务器仍按原setup_env.sh分别准备onnx、sapiens、metrabs运行时，权重只在云端下载。本机5B禁用但可导入云端标签。升级前停止旧任务，按新版协作指南安装小补丁，旧配方不兼容数据先归档，DWPose完整标签原样保留。\n\n顺序补齐当前5教师可执行：\n\n```bash\nHF_ENDPOINT=https://hf-mirror.com bash label_full_teachers.sh\n```\n\n按本地/云端分工时，直接使用协作指南第9节单个教师的完整命令，不要启动全量脚本重复另一端已分配的教师。全部合并后检查：\n\n```bash\n.venv/bin/python -B cloud/full_training_check.py teachers\n```\n\n只有真实非空坐标覆盖全部记录且身份匹配才通过。标签存work/data/index.sqlite，5教师完成后冻结bank再训练学生。已知或估计相机条件均有来源记录，估计条件下的3D不当真实测量。\n\n'''
    body=body[:start]+replacement+body[end:];body=body.replace('完整9个教师','当前5个教师').replace('全部9教师','全部5教师')
    body='> 2026-11-15更新：教师配方已改为5个家族代表，MeTRAbs对无内参图片也生成二维伪标签。原9教师/3万GPA限定说明已退役，以第8–9节及新版协作指南为准。\n\n'+body
    manual.write_text(body,encoding='utf-8');shutil.copyfile(manual,ROOT/'docs/FULL_TRAINING_MANUAL.md')
    registry=BASE/'配置/teacher_registry.json';old=json.loads(registry.read_text());old['teachers']=[t for t in old['teachers'] if t['model_id'] in plan['active_teachers']]
    for item in old['teachers']:item['primary_point_count']=primary[item['model_id']];item['review_point_count']=review[item['model_id']]
    old.update(date='2026-11-15',primary_models=len(primary),primary_and_review_models=5,recipe='0.3');registry.write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
