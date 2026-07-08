# OOD 泛化问题检查 Checklist

核心判断：

```text
ID 好 + OOD 差
→ 模型很可能学到了训练分布中有效、但跨分布不稳定的特征。
```

但不要一开始就只假设是 shortcut。还要验证是否存在：

```text
数据泄漏
验证集切分错误
OOD 定义不清
标签规则变化
类别比例变化
预处理不一致
训练/部署链路不一致
模型容量或预训练不足
```

---

# 1. 先定义清楚：什么是 ID，什么是 OOD

## 需要回答

* [ ] ID 数据来自哪里？
* [ ] OOD 数据来自哪里？
* [ ] OOD 和 ID 的差异是什么？
* [ ] OOD 是真实部署分布，还是人为构造的 stress test？
* [ ] OOD 变化的是输入、标签比例、标签规则，还是采集流程？
* [ ] OOD 数据是否有可靠标签？
* [ ] OOD 样本数量是否足够评估？

## 常见 OOD 维度

```text
不同时间
不同用户
不同地区
不同设备
不同数据源
不同场景
不同模板
不同类别组合
不同输入长度
不同背景/风格
不同采集流程
不同标注团队
```

## 要验证的可能性

```text
可能性 A：OOD 只是输入样式变了，标签规则没变。
可能性 B：OOD 的标签规则也变了，已经不是同一个任务。
可能性 C：OOD 数据标签噪声更大，不是模型泛化问题。
可能性 D：OOD 分布太远，训练集根本没有覆盖。
```

---

# 2. 检查数据切分方式

这是优先级最高的一项。

## 需要检查

* [ ] 当前 train / val / test 是随机切分吗？
* [ ] 同一个用户的数据是否同时出现在 train 和 val？
* [ ] 同一个来源的数据是否同时出现在 train 和 val？
* [ ] 同一个时间段的数据是否同时出现在 train 和 val？
* [ ] 同一个模板、场景、设备、文件来源是否同时出现在 train 和 val？
* [ ] 是否存在 near-duplicate？
* [ ] 是否存在同一原始样本被增强后分到不同 split 的情况？
* [ ] 是否存在泄漏字段，例如文件名、ID、路径、时间戳、source code、采集批次？

## 推荐切分方式

不要只做：

```text
随机切分 train / val / test
```

更推荐同时做：

```text
ID validation:
从训练分布中留出，用来看模型是否正常拟合。

OOD validation:
按 domain / source / time / user / device 留出，用来选模型和调参。

final OOD test:
最终评估，不参与模型选择。
```

例如：

```text
train:      domain A, B, C
ID val:     domain A, B, C 的 held-out 部分
OOD val:    domain D
OOD test:   domain E
```

## 要验证的可能性

```text
如果随机 val 很好，但按 source/time/user 切分后明显变差：
→ 原验证集太同源，模型可能利用了分布特定特征。

如果 train 和 val 有 near-duplicate：
→ ID 表现可能虚高。

如果 OOD val 和 OOD test 差异很大：
→ OOD 本身可能不是单一分布，需要进一步分组。
```

---

# 3. 建立分组指标，而不是只看平均指标

平均指标很容易掩盖 OOD 问题。

## 必须看的指标

* [ ] ID metric
* [ ] OOD metric
* [ ] ID-OOD gap
* [ ] worst-group metric
* [ ] 每个 group 的指标
* [ ] 每个 class 的指标
* [ ] 每个 source 的指标
* [ ] 每个时间段的指标
* [ ] 每个输入长度区间的指标
* [ ] 每个难度区间的指标
* [ ] OOD 错误样本的置信度
* [ ] calibration / ECE
* [ ] selective risk curve，如果模型允许拒识

## 推荐记录格式

```text
group_name
sample_count
ID/OOD
accuracy / F1 / AUC / loss
confidence_mean
error_count
top_error_type
```

## 要验证的可能性

```text
平均指标高，但某些 group 很差：
→ 模型主要适配了多数分布。

ID 高、OOD 低、worst-group 极低：
→ 很可能存在 shortcut 或 group imbalance。

OOD 错误置信度很高：
→ 模型不是“不确定”，而是学到了错误规律。

OOD loss 比 accuracy 更早恶化：
→ 训练中可能已经开始过拟合不稳定特征。
```

---

# 4. 检查训练曲线和 early stopping

## 需要画的曲线

* [ ] train loss
* [ ] ID validation loss
* [ ] ID validation metric
* [ ] OOD validation loss
* [ ] OOD validation metric
* [ ] worst-group metric
* [ ] confidence / entropy
* [ ] ID-OOD gap 随 epoch 的变化

## 重点观察

```text
epoch 增加时：
train loss 下降
ID val 继续上升
OOD val 先上升后下降
```

这说明模型后期可能越来越依赖 ID 分布里的不稳定特征。

## 要验证的可能性

```text
如果 OOD 在早期 checkpoint 更好：
→ early stopping 指标应该加入 OOD validation。

如果 ID 和 OOD 同时差：
→ 可能是模型能力、数据量或标签质量问题，不是单纯 OOD 问题。

如果 ID 持续上升但 OOD 持续下降：
→ 训练目标正在鼓励模型强化不稳定特征。
```

## 推荐 checkpoint 选择规则

不要只选：

```text
ID val 最好的 checkpoint
```

可以选：

```text
OOD val 最好的 checkpoint
```

或者：

```text
在 ID val 不低于某个阈值的前提下，选 OOD val 最好的 checkpoint。
```

例如：

```text
要求 ID acc ≥ 90%
然后在满足条件的 checkpoint 中选择 OOD acc 最高的模型。
```

---

# 5. 查找可能的 shortcut / 不稳定特征

## 需要列出所有可疑因素

按下面几类排查。

### 数据来源类

* [ ] source
* [ ] domain
* [ ] 采集批次
* [ ] 数据供应方
* [ ] 标注团队
* [ ] 文件路径
* [ ] 文件名
* [ ] 时间戳
* [ ] 用户 ID
* [ ] session ID

### 图像类

* [ ] 背景
* [ ] 光照
* [ ] 水印
* [ ] 边框
* [ ] 分辨率
* [ ] 压缩质量
* [ ] 相机型号
* [ ] 裁剪方式
* [ ] 颜色风格
* [ ] 拍摄角度
* [ ] 图像中非目标区域

### 文本类

* [ ] 模板词
* [ ] 固定格式
* [ ] 长度
* [ ] 标点风格
* [ ] 语言风格
* [ ] 特定实体名
* [ ] prompt 格式
* [ ] 特定来源的措辞
* [ ] HTML / markdown / metadata

### 表格类

* [ ] ID 字段
* [ ] 时间字段
* [ ] source 字段
* [ ] 缺失值模式
* [ ] 类别编码
* [ ] 后验泄漏特征
* [ ] 与标签高度相关但部署时不可用的字段
* [ ] 由标签间接生成的统计特征

### 序列 / 时间类

* [ ] 未来信息泄漏
* [ ] 滑窗切分泄漏
* [ ] 同一事件跨 split
* [ ] 周期性偏差
* [ ] 时间段和标签耦合
* [ ] 训练时间段和部署时间段不同

## 要验证的可能性

```text
如果某个非核心特征能单独预测标签：
→ 它可能是 shortcut。

如果去掉某个字段后 ID 下降但 OOD 上升：
→ 原模型可能依赖了该字段。

如果某个背景、模板、设备和标签高度相关：
→ 模型可能学到的是背景/模板/设备，而不是任务语义。
```

---

# 6. 训练 domain classifier

这是定位分布差异的高效方法。

## 做法

把样本标成：

```text
0 = ID
1 = OOD
```

然后训练一个简单分类器区分它们。

可以用：

```text
原始特征
模型 embedding
中间层表示
metadata
```

## 需要看

* [ ] domain classifier AUC
* [ ] 哪些特征最能区分 ID/OOD
* [ ] ID/OOD 在 embedding 空间是否分离
* [ ] OOD 错误样本是否集中在某些 domain
* [ ] domain classifier 依赖的特征是否和标签无关

## 要验证的可能性

```text
domain classifier 很容易区分 ID/OOD：
→ 分布差异明显。

domain classifier 主要依赖 source、模板、背景、设备：
→ 这些因素可能是 OOD gap 的来源。

模型主任务 embedding 中能强烈预测 domain：
→ 表征混入了大量分布特定信息。
```

---

# 7. 做反事实和扰动测试

目标是验证模型是否依赖不稳定因素。

## 基本原则

构造：

```text
标签应该不变，但 nuisance factor 变化
```

然后观察模型预测是否稳定。

## 图像任务

* [ ] 换背景
* [ ] 改光照
* [ ] 改颜色风格
* [ ] 改分辨率
* [ ] 加噪声
* [ ] 裁掉边缘
* [ ] 遮挡水印
* [ ] 只保留目标区域
* [ ] 只保留背景区域

## 文本任务

* [ ] 改写句式
* [ ] 替换同义词
* [ ] 改变实体名
* [ ] 改变输入长度
* [ ] 删除模板词
* [ ] 改 prompt 格式
* [ ] 删除来源标记
* [ ] 保留语义但改变风格

## 表格任务

* [ ] 打乱可疑 proxy feature
* [ ] 删除 source / ID 字段
* [ ] 对某些字段做 noise injection
* [ ] mask 掉高相关但可疑的字段
* [ ] 改变缺失值模式
* [ ] 固定核心变量，改变非核心变量

## 要验证的可能性

```text
如果标签语义不变，但模型预测大幅变化：
→ 模型对 nuisance factor 敏感。

如果只保留背景仍能预测：
→ 背景可能是 shortcut。

如果删除模板词后性能大幅下降：
→ 模型可能依赖模板，而不是语义。

如果打乱某个 metadata 后 ID 明显下降：
→ 该 metadata 可能存在泄漏或 proxy 作用。
```

---

# 8. 做错误样本分析

不要只看指标，要看具体错误。

## 需要采样

* [ ] ID 正确样本
* [ ] ID 错误样本
* [ ] OOD 正确样本
* [ ] OOD 错误样本
* [ ] OOD 高置信错误样本
* [ ] worst-group 错误样本
* [ ] 训练集中与 OOD 错误样本最近的样本

## 每个错误样本记录

```text
样本 ID
真实标签
预测标签
置信度
domain/source
输入长度
时间段
设备/模板/场景
错误类型
是否存在疑似 shortcut
最近邻训练样本
人工备注
```

## 要验证的可能性

```text
OOD 错误集中在某些 source：
→ source shift。

OOD 错误集中在某些类别：
→ class imbalance 或 label shift。

OOD 错误集中在某些组合：
→ 组合泛化不足。

OOD 错误和训练集中某些错误模式相似：
→ 模型学习了错误规则。

OOD 错误都是高置信：
→ 模型对错误 shortcut 很确信。
```

---

# 9. 检查 embedding / 表征空间

## 分析方法

* [ ] 用 UMAP / t-SNE / PCA 看 embedding
* [ ] 用颜色标注 label
* [ ] 用颜色标注 domain
* [ ] 用颜色标注 source
* [ ] 用颜色标注设备/模板/背景
* [ ] 看 OOD 错误样本落在哪里
* [ ] 看训练集 nearest neighbors

## probe 测试

冻结 encoder，在 embedding 上训练简单分类器预测：

```text
label
domain
source
device
background
template
time bucket
metadata group
```

## 要验证的可能性

```text
embedding 按 label 聚类：
→ 表征更接近任务语义。

embedding 按 source/domain 聚类：
→ 表征受分布因素主导。

domain 比 label 更容易被 probe 出来：
→ 表征编码了太多不稳定信息。

OOD 错误样本的最近邻不是同标签，而是同风格/同来源：
→ 模型表征可能偏向表面相似性。
```

---

# 10. 检查预处理和 train-serving skew

很多 OOD 问题其实来自链路不一致。

## 需要检查

* [ ] train 和 inference 的 resize 是否一致
* [ ] crop 是否一致
* [ ] normalization 统计量是否一致
* [ ] tokenizer 是否一致
* [ ] 特征工程是否一致
* [ ] 缺失值填充是否一致
* [ ] 类别编码是否一致
* [ ] 时间窗口构造是否一致
* [ ] batch size 是否影响 BatchNorm
* [ ] 线上是否有训练时没有的字段缺失
* [ ] 线上是否有不同的数据清洗规则
* [ ] prompt 模板是否变化
* [ ] 数据单位是否变化
* [ ] label mapping 是否变化

## 要验证的可能性

```text
如果 train 和 inference pipeline 不一致：
→ 可能不是泛化差，而是 serving skew。

如果 BatchNorm 在 OOD 下明显不稳定：
→ 可以尝试冻结 BN、换 LayerNorm/GroupNorm，或做 domain-specific BN。

如果线上缺失值模式不同：
→ 模型可能学到了训练中的缺失模式。
```

---

# 11. 检查标签质量和任务定义

OOD 差不一定都是模型问题。

## 需要检查

* [ ] ID 和 OOD 是否使用同一套标注标准？
* [ ] 标注者是否不同？
* [ ] OOD 标签噪声是否更高？
* [ ] OOD 样本是否更难？
* [ ] 是否存在 ambiguous label？
* [ ] 是否存在多标签但被当成单标签的问题？
* [ ] 类别边界在 OOD 中是否变化？
* [ ] 是否存在 concept shift？

## 要验证的可能性

```text
如果 OOD 标签规则和 ID 不一致：
→ 需要重新定义任务或分 domain 建模。

如果 OOD 样本本身更难：
→ 需要难度分层评估，不能只归因于 shortcut。

如果 OOD 标签噪声高：
→ 需要人工复核一部分 OOD 错误样本。
```

---

# 12. 检查类别比例和样本覆盖

## 需要统计

* [ ] ID 类别分布
* [ ] OOD 类别分布
* [ ] 每个 class 的样本数
* [ ] 每个 domain 的样本数
* [ ] class × domain 交叉表
* [ ] class × source 交叉表
* [ ] class × template 交叉表
* [ ] class × time 交叉表
* [ ] rare combinations
* [ ] missing combinations

## 重点看交叉表

例如：

```text
           domain A   domain B   domain C
class 0       1000       20          0
class 1         10      900        300
```

这种情况下，模型很容易学到：

```text
domain ≈ label
```

## 要验证的可能性

```text
如果 class 和 domain 高度耦合：
→ domain/source 可能成为 shortcut。

如果 OOD 出现训练中没有的组合：
→ 组合泛化不足。

如果 OOD class prior 不同：
→ 可能存在 label shift，需要校准或先验修正。

如果训练集中某些 group 样本太少：
→ 需要补数据或 group-balanced sampling。
```

---

# 13. 数据获取 Checklist

如果要修复 OOD，通常需要重新收集或重组数据。

## 优先获取的数据

* [ ] OOD 高置信错误样本
* [ ] worst-group 样本
* [ ] 少数 domain 样本
* [ ] 少数类别样本
* [ ] rare combination 样本
* [ ] 打破 shortcut 的反例
* [ ] 和部署环境一致的数据
* [ ] 不同 source / device / time 的数据
* [ ] 标签不变但 nuisance factor 变化的样本
* [ ] 同一语义在不同风格/模板/背景下的样本

## 重点是获取反相关样本

例如原数据中：

```text
背景 A → label 1
背景 B → label 0
```

需要补：

```text
背景 A → label 0
背景 B → label 1
```

否则模型仍然可以用背景做捷径。

## 数据获取目标

```text
让不稳定特征和标签解耦。
让每个 label 出现在多个 domain。
让每个 domain 中有多个 label。
让训练集覆盖部署中会出现的关键变化。
```

---

# 14. 修复实验 Checklist

不要一次改太多。建议做小规模 ablation。

## 数据层实验

* [ ] 重新按 domain/source/time/user 切分
* [ ] 删除疑似泄漏字段
* [ ] 平衡 class
* [ ] 平衡 domain
* [ ] 平衡 class × domain
* [ ] 补充 worst-group 数据
* [ ] 补充反例数据
* [ ] 加入 counterfactual 数据
* [ ] 增加 label-preserving augmentation
* [ ] 删除或弱化背景/模板/source 信息

## 归一化 / 预处理实验

* [ ] 统一输入格式
* [ ] 统一 resize / crop / padding
* [ ] 统一文本模板
* [ ] 去除 source marker
* [ ] 标准化数值特征
* [ ] 处理缺失值模式
* [ ] 冻结 BatchNorm
* [ ] 替换 BatchNorm 为 LayerNorm / GroupNorm
* [ ] 检查 train / inference pipeline 是否一致

## 训练算法实验

* [ ] stronger augmentation
* [ ] weight decay
* [ ] dropout
* [ ] label smoothing
* [ ] early stopping based on OOD val
* [ ] group-balanced sampling
* [ ] group reweighting
* [ ] group DRO
* [ ] domain adversarial training
* [ ] IRM / invariance objective
* [ ] contrastive / supervised contrastive learning
* [ ] consistency regularization
* [ ] adversarial training
* [ ] SAM
* [ ] pretrained encoder
* [ ] frozen encoder + small head
* [ ] ensemble

## 判断修复是否有效

一个改动比较可信的信号是：

```text
ID 略降或持平
OOD 上升
worst-group 上升
ID-OOD gap 变小
OOD 高置信错误减少
不同随机种子下稳定
```

一个改动不太可靠的信号是：

```text
ID 上升
OOD 不变或下降
worst-group 仍然很差
只在某一次随机种子上有效
只提高平均值，不提高最差 group
```

---

# 15. 需要验证的核心假设清单

可以按下面顺序逐个打勾。

## 假设 1：验证集太像训练集

验证方式：

```text
随机 split vs 按 domain/source/time split 对比。
```

判断：

```text
随机 split 好，domain split 差
→ 验证集没有暴露不稳定特征。
```

---

## 假设 2：存在数据泄漏

验证方式：

```text
删除 metadata / ID / path / timestamp / source 字段。
检查 near-duplicate。
检查同一用户/事件是否跨 split。
```

判断：

```text
删除某字段后 ID 大幅下降
→ 该字段可能泄漏或是强 proxy。
```

---

## 假设 3：模型依赖 shortcut

验证方式：

```text
反事实扰动。
只保留可疑特征。
删除可疑特征。
看 saliency / attention / feature importance。
```

判断：

```text
改变无关因素后预测大幅变化
→ 模型依赖不稳定因素。
```

---

## 假设 4：训练集覆盖不足

验证方式：

```text
统计 class × domain。
统计 rare combination。
看 OOD 样本最近邻。
看 OOD 是否落在训练 manifold 外。
```

判断：

```text
OOD 组合训练中没出现
→ 需要补数据、预训练或增强。
```

---

## 假设 5：类别比例变化

验证方式：

```text
比较 ID 和 OOD 的 label distribution。
看 per-class recall / precision。
```

判断：

```text
类别比例明显变化，但 P(y|x) 大致不变
→ label shift，可能需要校准、重加权或先验修正。
```

---

## 假设 6：标签规则变化

验证方式：

```text
人工复核 OOD 样本。
比较 ID/OOD 标注标准。
看同类样本是否被不同规则标注。
```

判断：

```text
同样输入在 ID/OOD 下标签定义不同
→ 不是普通泛化问题，而是 concept shift。
```

---

## 假设 7：预处理或部署链路不一致

验证方式：

```text
对同一个样本跑 train pipeline 和 inference pipeline。
逐步比较中间特征。
检查 normalization、tokenizer、特征工程、缺失值处理。
```

判断：

```text
pipeline 输出不一致
→ 先修 serving skew，再谈 OOD。
```

---

## 假设 8：模型表征能力不足

验证方式：

```text
换 pretrained encoder。
冻结 encoder 只训 head。
增大模型。
做自监督预训练。
看 embedding 是否按语义聚类。
```

判断：

```text
预训练 encoder 明显提高 OOD
→ 原模型表征不足，容易学局部 shortcut。
```

---

## 假设 9：模型过度自信

验证方式：

```text
看 OOD 错误样本置信度。
看 calibration curve。
看 ECE。
看 entropy。
```

判断：

```text
OOD 错误置信度很高
→ 需要修正训练目标、数据分布，也可以加拒识机制。
```

---

# 16. 推荐的排查顺序

实际项目里可以按这个顺序做：

```text
1. 明确定义 ID/OOD 差异
2. 检查 split 是否合理
3. 建立 ID val / OOD val / OOD test
4. 按 group/source/time/class 切指标
5. 训练 domain classifier
6. 查 class × domain 交叉表
7. 检查 metadata / source / timestamp / ID 泄漏
8. 做 OOD 错误样本分析
9. 做反事实扰动和 ablation
10. 看 embedding 和 nearest neighbors
11. 检查 train-serving pipeline
12. 复核 OOD 标签质量
13. 补 worst-group 和反例数据
14. 尝试 augmentation / normalization / group robust 方法
15. 用 OOD val 选 checkpoint
16. 最后只在 OOD test 上报告结果
```

---

# 17. 最小可执行版本

如果时间有限，至少做这 8 件事：

```text
1. 把验证集拆成 ID val 和 OOD val
2. 按 source/time/domain/class 切指标
3. 训练一个 ID-vs-OOD domain classifier
4. 统计 class × domain 交叉表
5. 删除 metadata/source/time/path 等可疑字段跑 ablation
6. 对 OOD 高置信错误样本做人工分析
7. 做几种 label-preserving 扰动，观察预测是否稳定
8. 用 OOD val 而不是只用 ID val 选 checkpoint
```

这 8 步通常能快速判断问题主要来自：

```text
切分问题
shortcut
数据覆盖不足
预处理不一致
标签问题
模型表征不足
```

---

# 18. 一句话版本

可以把整个 checklist 压缩成一句话：

> **先确认 OOD 到底变了什么；再检查验证集是否暴露了这种变化；然后通过分组指标、domain classifier、错误分析、扰动实验和 ablation 找到模型依赖的不稳定特征；最后通过重切数据、补反例、增强、归一化、去泄漏、group-robust 训练和 OOD validation 早停来削弱这些捷径。**

