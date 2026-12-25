# 实验五 多模态情感分析

从课程提供的 project5.zip 读取图文对，冻结 OpenAI CLIP ViT-B/32，比较单模态、拼接、等权、门控和类别加权门控。仓库不分发课程数据、模型权重或特征。

## 最终结果

提交方案为拼接分类头，中性类别得分在 softmax 前加 0.35，三个种子取概率平均。五折平均准确率 75.28%，Macro-F1 63.88%，中性 F1 39.78%。普通拼接对应为 75.53%、62.82%、36.31%。同一批训练数据用于开发和选模，以上数值不代表隐藏测试成绩。

第一阶段是调参预实验。第二阶段按 protocol.md 固定训练预算做五折验证和最终预测。最终文件为 results/cv_test.txt，按课程要求复制为提交包根目录的 test_without_label.txt。请勿使用第一阶段同名的预测文件。

## 环境和复现

Windows、Python 3.11.9、NVIDIA RTX 4070 Laptop 8 GB。GPU 提取特征，CPU 双线程训练分类头。使用支持 CUDA 12.4 的驱动。以下在 lab5 目录运行，按实际路径指定压缩包。保持压缩包内部的 project5/ 目录。工作文件放到仓库外。

```powershell
$archive = 'D:\data\project5.zip'
$work = '../../lab5-work'
New-Item -ItemType Directory -Force $work
python -m venv "$work/env"
$py = "$work/env/Scripts/python.exe"
& $py -m pip install setuptools==65.5.0 wheel==0.45.1
& $py -m pip install --no-build-isolation -r requirements.txt
& $py -m pip check
curl.exe -fL https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt -o "$work/model.pt"
& $py prepare.py $archive
& $py encode.py $archive "$work/model.pt" "$work/features.npz"
# 第一阶段，复现报告中的单折预实验
& $py train.py "$work/features.npz"
& $py verify.py $archive
# 第二阶段，五折、全量重训、生成最终预测及核验
& $py crossval.py "$work/features.npz"
& $py check_cv.py $archive
& $py paired.py
Copy-Item -LiteralPath results/cv_test.txt -Destination "$work/test_without_label.txt"
```

CLIP 的 setup.py 依赖 pkg_resources。如果安装时报缺失，先安装上面的 setuptools 与 wheel，再关闭构建隔离。不同硬件和库版本可能产生浮点差异。复跑会覆盖 results 中的同名结果，请使用副本。

## 数据处理和第一阶段

- prepare.py 按 GUID 读取两个清单，先用 UTF-8，再用 GB18030。对原始字节相同的文本或图片取传递闭包。StratifiedGroupKFold 五折打乱，随机种子 42，取第一折验证。生成 results/audit.json 和本地 split.csv。
- encode.py 验证权重 SHA-256，使用官方预处理和分词器，缓存按文本、图片排列的两组 512 维 L2 归一化向量，记录截断数到 encoder.json。
- model.py 定义六种分类头。train.py 固定数据划分，对学习率 0.001、0.0003 与 dropout 0.1、0.3 做全组合，每组使用 42、43、44 三个种子。AdamW，批量 256，权重衰减 0.01，至多 40 轮，验证 Macro-F1 连续 7 轮未提高时早停。
- results/trials.csv 为全部 72 次记录，summary.csv 为各方法按平均 Macro-F1 选出的配置。std 是三次 Macro-F1 的总体标准差。analysis.json 为三种子概率平均后的诊断。validation.csv 在本地生成，列出每条验证预测。短文本按去链接、去提及后不超过 5 个空白分词定义。
- 在融合方法中按三次 Macro-F1 均值选出拼接，学习率 0.001，dropout 0.1，平均准确率 75.78%，平均 Macro-F1 64.93%。固定每个种子的最佳轮数 15、12、11，在全部训练数据重训后平均概率，写入 results/test_without_label.txt。验证集用于选参，测试集没有公开真值。
- verify.py 用 sklearn 复核验证指标、混淆矩阵，检查分组、实验数量和测试顺序。成功时打印 PASS。保留 features.npz 时可以跳过重复编码。

## 五折验证和最终预测

- folds.py 在原始重复组上重新按种子 2026 划分。crossval.py 自动调用它，训练预算和筛选规则见 protocol.md。cv_runs.csv 记录 90 次训练，cv_metrics.csv 为每折的集成结果和诊断，cv_summary.csv 给出折间均值与总体标准差。偏置与屏蔽共用训练好的模型，static 表示仅将门控权重替换为相应训练折均值。
- 训练与评估不读取测试真值。selection.json 记录筛选结果。按选出的方法在全部 4000 条数据上用 42、43、44 分别训练 16 轮，输出 511 条预测。cv_predictions.csv 为本地折外记录，类别编码 0、1、2 依次代表负面、中性、正面。
- check_cv.py 逐折独立核对训练清单、分组、指标和测试顺序，并生成 cv_audit.json。paired.py 以组为单位在每折内配对重采样 2000 次，生成 paired.json。gate.csv 提供每个门控模型的权重分布。两份独立缓存复跑，结果一致。
- figures.py 仅供重绘已附的三张插图。绘图另用 Python 3.11、Matplotlib 3.7.2、NumPy 1.24.3 和课程模板的 Fandol 字体。先用 python -m pip install -r requirements-figures.txt 在单独绘图环境安装，再运行 python figures.py "FandolSong-Regular.otf的路径" "FandolHei-Regular.otf的路径"。图表默认写到 results 下，不改变训练文件。

## 参考

- Radford et al. [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html), ICML 2021。使用 [OpenAI CLIP](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33) 的模型、预处理和分词实现。
- [PyTorch](https://github.com/pytorch/pytorch) 提供分类头和优化器，[scikit-learn](https://github.com/scikit-learn/scikit-learn) 提供分层分组划分与复核指标。门控、消融和实验脚本为本实验实现。
