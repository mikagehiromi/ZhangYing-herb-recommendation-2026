# B_final 复现说明

只复现冻结候选特征之后的排序及提交生成。需要 Python 3.12、NumPy 及官方数据目录。请在本文件所在目录运行以下 PowerShell 命令。

~~~powershell
python -m pip install numpy
python replay.py "./data"
~~~

换电脑时将最后一个参数改为包含 user_features.csv、train_interactions.csv 和 test.csv 的目录。脚本按原历史格式写入本目录的 A.csv 和 B_final.csv，重复运行会覆盖这两个生成文件。请勿使用 python -O，以免跳过断言。

- features.npz 保存基础排序、36个候选、保护条件和修正信号，来自 result_robust73/test.npz。
- order.npy 保存基础集合原有的五个位置的排列，使未修改记录沿用 V53S 的序列化顺序。它不改变入选集合。
- votes.npz 保存五次分组重估的投票与提案，来自 result_stability81/test.npz。脚本独立重算候选集合并比对。
- metrics_vs_A.csv 为历史离线实验表。official 为逐记录均值，dedup 为去重加权均值。主汇总 all 不包括 stress 和 stress80。
- 原项目上游实现包括 learn73.py、baseline73.py、experts74.py、release74.py、backoff73.py、stability81.py、review81.py、robustB.py 与 final81.py。此目录不含完整上游训练依赖。

预期输出依次为 A 的摘要、71 26 6 和 B_final 的摘要。三项数字分别代表改动记录数、不同症状数和单个症状最多影响的记录数。

B_final.csv 应有6,753条数据行，SHA-256 为 fd19ef99f1f5bb63e2a00332885d2a80e65a20bb548826cd1476a515dd151884。平台提交时使用文件名 submission.csv。平台测试标签不公开，无法在本地重算平台分数。

本私有仓库仅供课程评审核验。缓存包含可还原预测结果的数据，课程禁止向其他同学共享预测和代码。请按课程要求控制教师访问权限，不要公开发布缓存、预测文件或课程数据。

