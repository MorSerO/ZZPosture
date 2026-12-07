# 教师供图加速补丁验收

日期：2026-11-14。

- `delivery.json`：小包/完整包摘要、生产代码与已测版本一致性、预测方法和学生checkpoint存储代码未改。
- `unit_tests_all.log`：49项回归通过；新输入测试覆盖像素、连接、预算/满缓存回收、源摘要锁及有界顺序预取。
- `workflow_tests_final.log`：512条旧/新标签与签名一致、普通中断保留已完成记录、精确进程匹配。
- `input_benchmark.json`：公平计入初始预留后的模拟6.42→0.82秒；旧试验报告单独保留previous_001，不是云端GPU测速。
- `real_coordinate_parity.json`：已有真实DWPose CPU4人体/133点坐标和响应差0，没有改封存预测或下载模型。
- `installer_verification.json`：旧目录1500标签、DB原字节、配置/环境/下载文件不变；补丁幂等且包含旧游标修复。
- `stop_helper_linux.json`：只停止测试创建的假教师，保留1500条及其他项目/学生；没有停止用户云端任务。
- `patch_package.json`：小补丁payload、可接受旧源码SHA及包摘要。

源代码预算通过可见预留与批量检查提速，未降低模型/分辨率/精度或缩减数据；GPU仍单模型单人体。真实云端吞吐与网络/磁盘占比需用户部署后查看performance.json。
