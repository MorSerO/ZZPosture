# 与既有COCO实验的指标对应

日期：2026-11-08。按用户要求，以目录中已经完成的COCO17程序作为指标参照。新实验主表采用2D定位准确性与完整姿态处理延迟；3D指标单独附表。

## 1. 主指标和字段

| 原COCO17字段 | GPA34字段 | 本次处理 |
| --- | --- | --- |
| pck_bboxdiag_005_pct | 同名 | 误差/未扩框对角线≤0.05的参考点比例，乘100显示百分比 |
| pck_bboxdiag_010_pct | 同名 | 同上，阈值0.10 |
| mean_error_px | 同名 | 所有有效参考点的欧氏像素误差均值 |
| normalized_mean_error | 同名 | 像素误差/未扩框对角线后的点均值 |
| persons、labelled_keypoints | 同名 | 实际人体数和参与统计的参考点数 |
| mean_pose_pipeline_ms | 同名 | 从RGB数组准备到同步获得姿态结果，排除读图、评分、画图 |
| p95_pose_pipeline_ms | 同名 | 同一计时口径的95分位延迟 |
| pose_pipeline_persons_per_second | 同名 | 1000/平均总延迟毫秒，不当作视频FPS |
| mean_inference_ms、p95_inference_ms | 保留但为空 | 导出API未单独暴露与旧session.run严格等价的网络计时段，不拿完整API耗时冒充 |
| mean_person_oks、coco_AP_pct/AP50/AP75 | 保留但为空 | 没有可直接套用的GPA34标准OKS参数，且参考框/面积与点集不同，不制造同名分数 |

CSV/JSON中的主PCK字段为0～100；内部兼容保留的无`_pct`字段为0～1。报告表使用百分比。

## 2. 相同公式与数据条件的区别

旧程序的框来自COCO人工人体框；本GPA标注没有已核实的同类独立人工框，因此以34个2D参考点极值构建紧框。新协议对传入框扩1.25倍，但归一化仍用扩框前对角线。

PCK/像素误差/归一化误差的数学实现已与旧`pose_benchmark/data_metrics.py`做独立回归对照：给定相同参考点、预测和框时数值一致。这个检查不等于把GPA框说成COCO人工框，也不代表不同数据、不同点集的原始分数能直接排名。

旧COCO通过v>0纳入已标注点；本GPA34来源为有效的动捕参考和投影，没有同类逐点可见性。全部34个有限参考参与，预测置信度不用于删困难点。

## 3. 部位和逐点比较

除每模型`per_joint.csv`外，每轮还生成：

- `body_parts_comparison.csv`：模型×10个部位的长表，含PCK@0.05%、PCK@0.10%、像素误差、归一化误差，3D量有明确独立列。
- `body_parts_pck05_wide.csv`：10个部位×所选模型的PCK@0.05%并列表。
- `joints_comparison.csv`：34个关节×模型的逐点准确性长表。
- `joints_pck05_wide.csv`：34关节×模型的PCK@0.05%并列表。
- `body_part_accuracy.png`、`joint_accuracy.png`：对应热力图。

部位分组如下，互不重叠且合计34点：

| 部位 | 点数 | 点名 |
| --- | ---: | --- |
| 头颈 | 3 | neck、head、htop |
| 躯干与骨盆中心 | 5 | pelv、spin、spi1、spi2、spi3 |
| 左肩臂 | 4 | lcla、lsho、lelb、lwri |
| 右肩臂 | 4 | rcla、rsho、relb、rwri |
| 左手 | 4 | lhan、lfin、lthu、lthu2 |
| 右手 | 4 | rhan、rfin、rthu、rthu2 |
| 左下肢 | 3 | lhip、lkne、lank |
| 右下肢 | 3 | rhip、rkne、rank |
| 左足 | 2 | lfoo、ltoe |
| 右足 | 2 | rfoo、rtoe |

每个部位按该组全部参考点计分；不同部位不先平均再当整体分数。整体分数应按点数加权。GPA头颈3点与旧COCO鼻眼耳等头部点定义不同，不能仅凭同一部位名称直接对比两套数据的分数。

## 4. 3D附加结果

相机绝对MPJPE、根点相对MPJPE、PA-MPJPE、PCK3D@150mm继续保存，但不替代主PCK与部位准确率表。新增的3D输出用于解释MeTRAbs特性，不拿它与没有3D真值的COCO旧结果混排名。

如果以后需要把旧11模型和新4模型的COCO AP也严格放在同一表中，应在相同COCO图片、同17点、同面积/忽略规则和排序口径下另做对照；本次GPA34程序没有伪装成这个额外实验。
