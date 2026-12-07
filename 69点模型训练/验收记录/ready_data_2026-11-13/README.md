# 现成资料与云端入口核查

日期：2026-11-13。

- `data_package.json`：资料ZIP的大小、摘要、CRC及3万GPA训练图核查。
- `actual_data_workflow.json/log`：在不同目录、共享原始输入字节，实际执行资料校验、路径解析、COCO清单生成及379813条记录建索引；没有训练。
- `unit_tests_final_002.log`：当前26项检查通过。包含硬链接去重、空间上限、GPA流式小配额、安全解包及合成下载；先前日志为开发记录，不覆盖失败历史。
- `model_source_heads.json`：10教师各选主下载入口只做HEAD，均200，未读取模型正文。不能替代云端实际下载、逐文件SHA及GPU验收。
- 版本v1.1的源码包完整性/26条缩小流程/5脚本语法记录在相邻`trainer_delivery_2026-11-13/`。

下载来源与筛选记录在上一级`wholebody_train_download_2026-11-13.json`、`openimages_person_download_2026-11-13.json`及训练程序work/datasets/gpa_train/source_receipt.json。旧GPA测试数据未进入本批训练子集；跨来源像素重复审计尚未完成，GPA8独立质量参考尚未准备。

正式工作目录没有建立训练索引、生成教师标签或开训。用户上传后按《云端上传与启动.md》执行。新增真实模型权重只在云端按命令取得，本轮本机没有下载。
