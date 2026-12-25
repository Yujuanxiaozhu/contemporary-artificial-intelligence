# 实验五 多模态情感分析

从课程提供的 project5.zip 读取图文对。比较两种 CLIP、推文情感特征、图文核交互和分两步判断中性与正负的方案。仓库不分发课程数据、模型权重、逐条标签或特征。

## 最终结果

最终使用四路核岭预测、情感概率、近邻和分歧信息。先按中性概率 0.28 判别，再区分正负。外层五折平均准确率 77.05%，Macro-F1 67.06%，中性 F1 44.90%，中性召回率 40.90%。同一批数据用于多轮开发，以上为验证结果，不能代替隐藏测试成绩。

唯一提交结果来自第四阶段的 results/cascade_test.txt。复制到提交包根目录并命名为 test_without_label.txt。第一阶段、第二阶段和第三阶段的输出为对照记录，分别是 results/test_without_label.txt、results/cv_test.txt 和 results/nested_test.txt。

## 环境和复现

Windows、Python 3.11.9、NVIDIA RTX 4070 Laptop 8 GB。GPU 提取特征，前两阶段 CPU 双线程，后两阶段数值计算限制为 4 线程。使用支持 CUDA 12.4 的驱动。以下在 lab5 目录运行，按实际路径指定压缩包。保持压缩包内部的 project5/ 目录。工作文件放到仓库外。需要 curl 及可访问的 PyTorch、GitHub、OpenAI 和 Hugging Face 下载源。首次运行会下载三个模型共约 1.79 GB，另需 Python 依赖的空间。

```powershell
$archive = 'D:\data\project5.zip'
$work = '../../lab5-work'
New-Item -ItemType Directory -Force $work
python -m venv "$work/env"
$py = "$work/env/Scripts/python.exe"
& $py -m pip install setuptools==65.5.0 wheel==0.45.1
& $py -m pip install --no-build-isolation -r requirements.txt
& $py -m pip check
& $py weights.py $work
& $py prepare.py $archive
& $py encode.py $archive "$work/model.pt" "$work/features.npz"
# 第一阶段，复现报告中的单折预实验
& $py train.py "$work/features.npz"
& $py verify.py $archive
# 第二阶段，五折神经分类头基线
& $py crossval.py "$work/features.npz"
& $py check_cv.py $archive
& $py paired.py
# 第三阶段，补充特征与分组嵌套验证
& $py social.py $archive "$work/roberta" "$work/social.npz"
& $py encode.py $archive "$work/large.pt" "$work/large.npz" large
& $py nested.py $archive $work
& $py audit_nested.py $archive
# 第四阶段，折外训练的两步分类及提交结果
& $py neutral.py $archive $work
& $py audit_cascade.py $archive
Copy-Item -LiteralPath results/cascade_test.txt -Destination "$work/test_without_label.txt"
```

CLIP 的 setup.py 依赖 pkg_resources。如果安装时报缺失，先安装上面的 setuptools 与 wheel，再关闭构建隔离。不同硬件和库版本可能产生浮点差异。复跑会覆盖 results 中的同名结果，请使用副本。

## 数据处理和第一阶段

- prepare.py 按 GUID 读取两个清单，先用 UTF-8，再用 GB18030。对原始字节相同的文本或图片取传递闭包。StratifiedGroupKFold 五折打乱，随机种子 42，取第一折验证。生成 results/audit.json 和本地 split.csv。
- encode.py 验证权重 SHA-256，使用官方预处理和分词器，缓存按文本、图片排列的两组 512 维 L2 归一化向量，记录截断数到 encoder.json。
- model.py 定义六种分类头。train.py 固定数据划分，对学习率 0.001、0.0003 与 dropout 0.1、0.3 做全组合，每组使用 42、43、44 三个种子。AdamW，批量 256，权重衰减 0.01，至多 40 轮，验证 Macro-F1 连续 7 轮未提高时早停。
- results/trials.csv 为全部 72 次记录，summary.csv 为各方法按平均 Macro-F1 选出的配置。std 是三次 Macro-F1 的总体标准差。analysis.json 为三种子概率平均后的诊断。validation.csv 在本地生成，列出每条验证预测。短文本按去链接、去提及后不超过 5 个空白分词定义。
- 在融合方法中按三次 Macro-F1 均值选出拼接，学习率 0.001，dropout 0.1，平均准确率 75.78%，平均 Macro-F1 64.93%。固定每个种子的最佳轮数 15、12、11，在全部训练数据重训后平均概率，写入 results/test_without_label.txt。验证集用于选参，测试集没有公开真值。
- verify.py 用 sklearn 复核验证指标、混淆矩阵，检查分组、实验数量和测试顺序。成功时打印 PASS。保留 features.npz 时可以跳过重复编码。

## 第二阶段的五折对照

- folds.py 在原始重复组上重新按种子 2026 划分。crossval.py 自动调用它，训练预算和筛选规则见 protocol.md。cv_runs.csv 记录 90 次训练，cv_metrics.csv 为每折的集成结果和诊断，cv_summary.csv 给出折间均值与总体标准差。偏置与屏蔽共用训练好的模型，static 表示仅将门控权重替换为相应训练折均值。
- 训练与评估不读取测试真值。selection.json 记录筛选结果。按选出的方法在全部 4000 条数据上用 42、43、44 分别训练 16 轮，输出 511 条预测。cv_predictions.csv 为本地折外记录，类别编码 0、1、2 依次代表负面、中性、正面。
- check_cv.py 逐折独立核对训练清单、分组、指标和测试顺序，并生成 cv_audit.json。paired.py 以组为单位在每折内配对重采样 2000 次，生成 paired.json。gate.csv 提供每个门控模型的权重分布。两份独立缓存复跑，结果一致。
- figures.py 仅供重绘已附的三张插图。绘图另用 Python 3.11、Matplotlib 3.7.2、NumPy 1.24.3 和课程模板的 Fandol 字体。先用 python -m pip install -r requirements-figures.txt 在单独绘图环境安装，再运行 python figures.py "FandolSong-Regular.otf的路径" "FandolHei-Regular.otf的路径"。图表默认写到 results 下，不改变训练文件。

## 第三和第四阶段

- weights.py 固定权重来源和 SHA-256。social.py 冻结 Cardiff NLP 的推文情感模型，按模型卡将提及和网址替换为占位符，最多 128 个词元。使用倒数第四个隐藏状态的首位向量和三类概率。所有推理在本机进行。文本清洗与编码均不读取标签。
- views.py 分别按 0.35、0.65 合并 CLIP B/32 与 L/14 余弦相似度，得到 T 和 V。文本再按 0.55、0.20、0.15、0.10 混合 T、隐藏向量高斯核、概率余弦核和字符哈希核。字符采用 3 至 5 元片段、262144 维、非负哈希及 L2 归一化。相似度矩阵预计算不使用标签或全体样本的统计量。
- nested_protocol.md 在第三阶段运行前固定规则。nested.py 在每个外折内三折选参，最后在全部标注数据上再选一次。inner_search.csv 中 outer=0 表示全量训练。inner_selected.csv、outer_metrics.csv 和 nested_summary.csv 分别是选参、逐折和汇总记录。audit_nested.py 复算并生成 nested_audit.json。
- neutral_protocol.md 记录看到第三阶段结果之后追加的探索。neutral.py 对每个训练集生成三折折外得分，构造 34 维输入，用标准化和两个逻辑回归做分类。训练时仅从当前内折训练部分取近邻，推理时使用完整外折训练部分。全量阶段按相同方式重建折外输入，重训四个核岭模型，再预测 511 条。全程不读测试标签。cascade_folds.csv 和 cascade_summary.csv 为对照记录，cut0.28 和 cascade 是同一主方案。
- audit_cascade.py 独立检查原始清单、分组、指标与提交分数。cascade_audit.json 的矩阵行是真值，列是预测，顺序为负面、中性、正面。paired 内区间为折内逐组配对重采样 2000 次的百分位，依次是准确率、Macro-F1、中性 F1，单位为 0 至 1。两份 audit 脚本均需前面阶段产生的本地文件，不能只靠仓库内的汇总结果运行。
- 仅复现最终提交预测可依次运行 weights.py、prepare.py、两次 encode.py、social.py 和 neutral.py。复现报告的对照与核验请按完整命令运行。用单独绘图环境安装 requirements-figures.txt 后执行 python study_figures.py "FandolSong-Regular.otf的路径" "FandolHei-Regular.otf的路径" 可从实测结果生成 architecture、pair_folds、confusion 和 cut_sweep 四个 PNG。

## 参考

- Loureiro et al. [TimeLMs](https://aclanthology.org/2022.acl-demo.25/), ACL 2022。使用 [Cardiff NLP 发布的推文情感分类权重与分词设置](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)，许可 CC BY 4.0。权重未修改、未随包分发。模型加载使用 [Transformers](https://github.com/huggingface/transformers)。

- Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html), ICML 2021。使用 [OpenAI CLIP](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33) 的模型、预处理和分词实现。
- [PyTorch](https://github.com/pytorch/pytorch) 提供分类头和优化器，[scikit-learn](https://github.com/scikit-learn/scikit-learn) 提供分层分组划分与复核指标。门控、消融和实验脚本为本实验实现。
