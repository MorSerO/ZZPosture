# 完整手册与教师复核修订验收

日期：2026-11-13。

- `manual_checks.json`：统一手册同文、34条CLI参数、44命令块、两档完整轮数和预期更新数核对。
- `unit_tests_final.log`：33项回归通过；含完整配置、截断拒绝、旧映射拒绝及未知内参不读取图片。
- `full_profile_data_check.json`：在已有隔离实际索引上核对全量数据与GT计数，没有训练。
- `delivery.json`：最终源码包摘要、53文件、6脚本及手册命令块语法与同文核查。
- 独立解压26条缩小流程记录保留在相邻trainer_delivery_2026-11-13目录及.cache/training_release_005。

G1/G6的复核选择已修订，原主教师及逐点实测排名不变。调整依据与未测边界在上一级gpa_review_revision_2026-11-13.json。本记录不表示新复核组合、完整4090D训练或69点可靠性已经实际验证。
