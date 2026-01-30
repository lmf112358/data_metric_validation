# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

这是一个数据验收指标计算工具，用于评估 AI 电话外呼/猎头沟通场景下的人工生成单轮用户回复数据集质量。基于《人工生成单轮用户回复数据集——验收标准文档》实现。

## 核心架构

### 主要类结构

- **`DataAcceptanceMetrics`** - 基础指标计算器，提供：
  - 文本分词（jieba 或简单字符分割）
  - 嵌入向量获取（TF-IDF 或 sentence-transformers）
  - 话术形态推断（YesNo/Confirm/RequestContact/Open/Choice）
  - 回复形态判断（affirm/deny/askback/question/refuse/provide_contact/other）
  - 复杂度评分（0-6分）

- **`MetricCalculator`** - 指标计算主类，按节点分组计算指标：
  - **指标A（脚本对齐度）**：A1 回复-话术相关性（嵌入相似度 0.7 + 锚词覆盖率 0.3），A2 话术形态匹配率
  - **指标B（重复度）**：同(node, intent)内的语义近重复率（阈值0.95）
  - **指标C（可分性）**：C1 Silhouette系数，C2 P10(Δ)安全间隔
  - **指标D（复杂度）**：简单/中等/复杂样本分布
  - **指标E（拟合真实度）**：待实现 - 真假可分性 AUROC、JS 散度

### 数据流

1. `load_data_from_excel()` - 从 Excel/TSV 文件加载数据
2. `_flatten_data()` - 展平嵌套的 samples 列为扁平化结构
3. `_calculate_metric_*()` - 按指标类型分别计算
4. 输出 JSON 报告 + 控制台打印

### 数据文件说明

**data_template.xlsx** - 生成数据模板，主要列：
- `Number` - 序号
- `节点` - 节点名称（如"招呼语"、"开场白"、"索要微信-1"等）
- `意图` - 意图名称（如"肯定身份"、"用户主动提出加微"等）
- `意图类别` - 意向类/提问类/全局意图
- `机器人消息` - 该节点的 AI 话术
- `示例` - 用户回复样本，格式为 `"1、xxx\n2、xxx\n3、xxx..."`
- `修改建议` - 备注列

**节点配置.xlsx** - 节点元数据，列：
- `flow_id`, `node_id`, `node_name` - 流程/节点标识
- `intent_names` - 该节点允许的意图
- `global_node` - 是否为全局节点
- `description`, `reply_text` - 描述和回复话术
- `is_root`, `is_end` - 是否为起始/结束节点

**意图仓库.xlsx** - 意图定义，列：
- `id`, `name` - 意图ID和名称
- `type` - 意向类/提问类/全局意图
- `description` - 意图描述

**results.json** - 指标计算结果输出

## 常用命令

### 安装依赖

```bash
# 基础依赖（TF-IDF 模式）
pip install pandas numpy openpyxl

# 推荐完整依赖
pip install -r requirements.txt
```

### 运行脚本

```bash
# TF-IDF 模式（较快，精度略低）
python data_acceptance_metrics.py -i your_data.xlsx -o results.json

# 嵌入模型模式（推荐，使用 BAAI/bge-small-zh-v1.5）
python data_acceptance_metrics.py -i your_data.xlsx -o results.json --use-embedding
```

### 查看结果

结果文件为 JSON 格式，包含 `summary`、`metrics`（A/B/C/D 四类指标）、`node_details` 三部分。

## 数据格式要求

支持两种 Excel 格式：

**格式1（新验收数据格式）**：
- 列：`Number`、`节点`、`意图`、`意图类别`、`机器人消息`、`示例`
- `示例` 列内容：`"1、xxx\n2、xxx\n3、xxx..."`

**格式2（旧格式）**：
- 列：`节点`、`意图`、`AI话术`、`样本1`~`样本30`

参考 `data_template.xlsx` 作为模板。

## 主要指标与验收门槛

| 指标 | 说明 | 门槛 |
|------|------|------|
| **A1 回复-话术相关性** | 嵌入相似度(0.7) + 锚词覆盖率(0.3) | high_align_rate(≥0.7) ≥ 70%<br>low_align_rate(<0.5) ≤ 20% |
| **A2 话术形态匹配率** | 回复形态与话术形态匹配程度 | form_match_rate ≥ 80% |
| **B 语义近重复率** | 同(node, intent)内相似度≥0.95的比例 | near_dup_rate ≤ 1-2%<br>P95(nn) ≤ 0.95 |
| **D 复杂度分布** | 简单(0-1)/中等(2-3)/复杂(≥4)占比 | 简单 35-50%<br>中等 35-50%<br>复杂 10-20% |
| **E 拟合真实度** | 真假可分性 AUROC、JS 散度（待实现） | AUROC ≤ 0.65<br>JS（句长/口语特征）尽量小 |

## 依赖说明

所有依赖均为可选，脚本会优雅降级：
- `scikit-learn` 未安装 → 跳过 Silhouette 计算
- `sentence-transformers` 未安装 → 使用 TF-IDF 替代
- `jieba` 未安装 → 使用简单字符分割

嵌入模型首次使用时会自动下载（约 400MB），之后缓存到本地。
