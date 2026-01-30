

import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import Dict, List, Any
import re
import json
import os
import requests

# 可选依赖导入，如果未安装会提示
try:
    from sklearn.metrics import silhouette_score
    from sklearn.feature_extraction.text import TfidfVectorizer
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("警告: sklearn 未安装，Silhouette系数计算将跳过。请运行: pip install scikit-learn")

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("警告: sentence-transformers 未安装，将使用TF-IDF作为替代。建议运行: pip install sentence-transformers")

try:
    import jieba
    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False
    print("警告: jieba 未安装，将使用简单分词。建议运行: pip install jieba")

# 获取 API Key
MAI_GPT_ACCOUNT = os.environ.get("MAI_GPT_ACCOUNT", "")


class EmbedEndpoint:
    """嵌入模型 API 端点配置"""

    def __init__(self, base_url: str, api_key: str, model: str, dimensions: int):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """通过 API 获取文本嵌入"""
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = requests.post(
                    self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": self.model,
                        "input": batch
                    },
                    timeout=60
                )
                response.raise_for_status()
                result = response.json()
                batch_embeddings = [item["embedding"] for item in result["data"]]
                embeddings.extend(batch_embeddings)
            except Exception as e:
                print(f"API 调用失败: {e}")
                raise
        return np.array(embeddings)


# 嵌入模型配置
MODEL_CONFIGS = {
    "openai": EmbedEndpoint(
        base_url='http://maigpt.in.taou.com/rpc/platforms/go_pbs/maigpt/proxy/v1/embeddings',
        api_key=MAI_GPT_ACCOUNT,
        model="text-embedding-ada-002",
        dimensions=2048
    ),
    "qwen3": EmbedEndpoint(
        base_url='http://maigpt.in.taou.com/rpc/platforms/go_pbs/maigpt/proxy/qianwen/compatible-mode/v1',
        api_key=MAI_GPT_ACCOUNT,
        model='text-embedding-v4',
        dimensions=512
    ),
}


class DataAcceptanceMetrics:
    """数据验收指标计算器"""

    def __init__(self, use_embedding_model: bool = False, use_api: bool = False,
                 model_name: str = "BAAI/bge-small-zh-v1.5", api_model: str = "qwen3"):
        """
        初始化指标计算器

        Args:
            use_embedding_model: 是否使用本地嵌入模型（sentence-transformers），否则使用TF-IDF
            use_api: 是否使用API调用嵌入模型
            model_name: 本地嵌入模型名称
            api_model: API模型名称，可选: "openai", "qwen3"
        """
        self.use_embedding_model = use_embedding_model
        self.use_api = use_api
        self.model_name = model_name
        self.api_model = api_model
        self.embedding_model = None
        self.api_endpoint = None
        self.tfidf_vectorizer = None

        if use_api:
            if api_model in MODEL_CONFIGS:
                print(f"使用API嵌入模型: {api_model}")
                self.api_endpoint = MODEL_CONFIGS[api_model]
                if not self.api_endpoint.api_key:
                    print(f"警告: 环境变量 MAI_GPT_ACCOUNT 未设置，API调用可能失败")
            else:
                print(f"警告: 未知的API模型 {api_model}，可用选项: {list(MODEL_CONFIGS.keys())}")
                self.use_api = False
        elif use_embedding_model and HAS_SENTENCE_TRANSFORMERS:
            print(f"加载本地嵌入模型: {model_name}")
            try:
                self.embedding_model = SentenceTransformer(model_name)
            except Exception as e:
                print(f"警告: 加载嵌入模型失败 ({e})，回退到TF-IDF模式")
                self.use_embedding_model = False
                self.embedding_model = None
        else:
            print("使用TF-IDF作为文本表示")

        # 回复形态规则
        self.response_form_rules = {
            'affirm': ['嗯', '行', '好', '可以', '是', '对', '是的', '好的', '没问题', '没问题', '当然', '确实', '是的的', '对啊'],
            'deny': ['不', '不是', '不行', '不可以', '不能', '没有', '没什么', '不方便', '没时间', '不需要'],
            'refuse': ['不需要', '不用了', '算了', '别打了', '不要再打', '没兴趣', '不考虑'],
            'askback': ['你们', '哪家', '什么公司', '什么职位', '多少钱', '薪资多少', '具体做什么', '是干嘛的', '介绍一下'],
            'question': ['吗', '?', '?', '怎么样', '如何', '什么', '哪', '谁', '什么时候', '哪里', '为什么'],
            'provide_contact': ['电话', '手机', '微信', '邮箱', '联系', '@', '138', '139', '186', '158', '188'],
            'other': []  # 兜底
        }

        # 否定/转折词
        self.negation_words = ['不', '不是', '没', '没有', '别', '否']
        self.conjunction_words = ['但是', '不过', '可是', '但是', '只是']

        # 条件/列举词
        self.condition_words = ['如果', '要是', '假如', '假如', '只要']
        self.enumeration_words = ['还有', '另外', '以及', '此外', '再者']

        # 口语填充词
        self.filler_words = ['嗯', '啊', '额', '那个', '这个', '呃', '哎', '哦', '哎哟', '话说', '就是']

        # ASR噪声标记
        self.asr_noise_patterns = [
            #r'\[.*?\]',  # [笑声]、[停顿]等
            r'呃+',  # 呃呃呃
            r'嗯+',   # 嗯嗯嗯
        ]

    def _tokenize(self, text: str) -> List[str]:
        """文本分词"""
        if HAS_JIEBA:
            return list(jieba.cut(text))
        else:
            # 简单按字符分割（中文）
            return [c for c in text if c.strip()]

    def _get_embeddings(self, texts: List[str]) -> np.ndarray:
        """获取文本嵌入向量"""
        if self.use_api and self.api_endpoint:
            embeddings = self.api_endpoint.encode(texts)
            # 归一化
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return embeddings / norms
        elif self.use_embedding_model and self.embedding_model:
            return self.embedding_model.encode(texts, normalize_embeddings=True)
        else:
            if self.tfidf_vectorizer is None:
                self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, token_pattern=r'(?u)\b\w+\b')
                self.tfidf_vectorizer.fit(texts)
            vectors = self.tfidf_vectorizer.transform(texts).toarray()
            # 归一化
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1
            return vectors / norms

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """计算余弦相似度"""
        return np.dot(v1, v2.T)

    def _extract_script_summary(self, script: str) -> str:
        """提取话术摘要（简化版，实际可用LLM或规则）"""
        # 简单处理：移除标点，取前50字
        script = re.sub(r'[^\w\s]', '', script)
        return script[:50]

    def _extract_anchor_vocab(self, script: str) -> Dict[str, float]:
        """提取话术锚词集合"""
        tokens = self._tokenize(script)
        # 过滤停用词和短词
        tokens = [t for t in tokens if len(t) >= 2 and t not in '的了个是了在吗']
        # 统计词频作为权重
        freq = Counter(tokens)
        # 归一化
        total = sum(freq.values())
        return {w: f/total for w, f in freq.items()}

    def _get_response_form(self, user_text: str) -> str:
        """判断回复形态"""
        user_text = user_text.lower()
        for form, patterns in self.response_form_rules.items():
            if form == 'other':
                continue
            for pattern in patterns:
                if pattern in user_text:
                    return form
        return 'other'

    def _calc_complexity_score(self, user_text: str) -> int:
        """计算复杂度评分 (0-6)"""
        score = 0

        # 1. 长度 > 10
        if len(user_text) > 10:
            score += 1

        # 2. 口语填充/断句
        if any(f in user_text for f in self.filler_words):
            score += 1

        # 3. ASR噪声
        if any(re.search(p, user_text) for p in self.asr_noise_patterns):
            score += 1

        # 4. 否定/转折
        if any(n in user_text for n in self.negation_words):
            score += 1
        if any(c in user_text for c in self.conjunction_words):
            score += 0.5

        # 5. 条件/列举
        if any(cond in user_text for cond in self.condition_words):
            score += 1
        if any(enu in user_text for enu in self.enumeration_words):
            score += 0.5

        # 6. 极端形式
        if len(user_text) < 5 or len(user_text) > 60:
            score += 1

        return min(int(score), 6)

    def _infer_question_form(self, script: str) -> str:
        """推断话术形态"""
        script = script.lower()
        if any(p in script for p in ['吗', '?', '对吗', '是不是', '可以吗', '好吗']):
            return 'YesNo'
        elif any(p in script for p in ['确认', '核实', '确定']):
            return 'Confirm'
        elif any(p in script for p in ['电话', '手机', '微信', '联系方式', '怎么联系']):
            return 'RequestContact'
        elif any(p in script for p in ['或者', '还是', '哪个', '还是']):
            return 'Choice'
        else:
            return 'Open'

    def _get_allowed_forms(self, question_form: str) -> List[str]:
        """根据话术形态获取允许的回复形态"""
        form_mapping = {
            'YesNo': ['affirm', 'deny', 'other'],
            'Confirm': ['affirm', 'deny', 'provide_contact', 'other'],
            'RequestContact': ['provide_contact', 'refuse', 'askback', 'other'],
            'Open': ['affirm', 'deny', 'question', 'askback', 'provide_contact', 'refuse', 'other'],
            'Choice': ['question', 'affirm', 'askback', 'other']
        }
        return form_mapping.get(question_form, ['affirm', 'deny', 'question', 'askback', 'provide_contact', 'refuse', 'other'])


class MetricCalculator:
    """指标计算主类"""

    def __init__(self, use_embedding_model: bool = False, use_api: bool = False,
                 model_name: str = "BAAI/bge-small-zh-v1.5", api_model: str = "qwen3"):
        self.acceptance = DataAcceptanceMetrics(use_embedding_model, use_api, model_name, api_model)

    def calculate(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        计算所有指标

        Args:
            data: 数据列表，每个元素包含 node_id, reply_text, intent, samples (列表)
                  或扁平化后的列表，每个元素包含 node_id, reply_text, intent, user_text

        Returns:
            指标结果字典
        """
        # 处理数据格式
        flat_data = self._flatten_data(data)

        if not flat_data:
            return {"error": "数据为空"}

        # 按节点分组
        node_groups = defaultdict(list)
        for item in flat_data:
            key = item['node_id']
            node_groups[key].append(item)

        # 计算各指标
        results = {
            "summary": {
                "total_samples": len(flat_data),
                "total_nodes": len(node_groups),
                "samples_per_node": {k: len(v) for k, v in node_groups.items()}
            },
            "metrics": {
                "A": self._calculate_metric_a(node_groups),
                "B": self._calculate_metric_b(node_groups),
                "C": self._calculate_metric_c(node_groups),
                "D": self._calculate_metric_d(flat_data)
            },
            "node_details": {}
        }

        # 添加节点详情
        for node_id, items in node_groups.items():
            results["node_details"][node_id] = {
                "sample_count": len(items),
                "intents": list(set(i['intent'] for i in items)),
                "reply_text": items[0].get('reply_text', '')
            }

        return results

    def _flatten_data(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """展平数据格式"""
        flat = []

        # 检查数据格式
        if data and 'samples' in data[0]:
            # 格式1: [{node_id, reply_text, intent, samples: [...]}]
            for item in data:
                node_id = item.get('node_id', '')
                reply_text = item.get('reply_text', '')
                intent = item.get('intent', '')
                samples = item.get('samples', [])

                for sample in samples:
                    flat.append({
                        'node_id': node_id,
                        'reply_text': reply_text,
                        'intent': intent,
                        'user_text': sample
                    })
        else:
            # 格式2: [{node_id, reply_text, intent, user_text}]
            flat = data

        return flat

    def _calculate_metric_a(self, node_groups: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """指标A: 脚本对齐度"""
        results = {
            "A1_sim_to_script": {},
            "A2_form_match_rate": {}
        }

        for node_id, items in node_groups.items():
            reply_text = items[0].get('reply_text', '')
            user_texts = [i['user_text'] for i in items]

            # A1: 回复-话术相关性
            script_summary = self.acceptance._extract_script_summary(reply_text)
            anchor_vocab = self.acceptance._extract_anchor_vocab(reply_text)

            # 计算嵌入
            all_texts = user_texts + [script_summary]
            embeddings = self.acceptance._get_embeddings(all_texts)
            user_embeds = embeddings[:-1]
            script_embed = embeddings[-1]

            # 句向量相似度
            s1 = np.dot(user_embeds, script_embed)

            # 锚词命中率
            anchor_hits = []
            for user_text in user_texts:
                tokens = set(self.acceptance._tokenize(user_text))
                hit_weight = sum(weight for word, weight in anchor_vocab.items() if word in tokens)
                total_weight = sum(anchor_vocab.values())
                anchor_hits.append(hit_weight / total_weight if total_weight > 0 else 0)

            anchor_hits = np.array(anchor_hits)

            # 融合
            sim_to_script = 0.7 * s1 + 0.3 * anchor_hits

            # 统计
            high_align_rate = np.mean(sim_to_script >= 0.7)
            low_align_rate = np.mean(sim_to_script < 0.5)

            results["A1_sim_to_script"][node_id] = {
                "mean": float(np.mean(sim_to_script)),
                "high_align_rate": float(high_align_rate),
                "low_align_rate": float(low_align_rate),
                "min": float(np.min(sim_to_script)),
                "max": float(np.max(sim_to_script)),
                "std": float(np.std(sim_to_script)),
                "per_sample": [float(s) for s in sim_to_script]
            }

            # A2: 话术形态匹配率
            question_form = self.acceptance._infer_question_form(reply_text)
            allowed_forms = self.acceptance._get_allowed_forms(question_form)

            form_matches = []
            for user_text in user_texts:
                response_form = self.acceptance._get_response_form(user_text)
                form_matches.append(1 if response_form in allowed_forms else 0)

            form_match_rate = np.mean(form_matches)
            form_mismatch_rate = np.mean([1 - m for m in form_matches])

            results["A2_form_match_rate"][node_id] = {
                "form_match_rate": float(form_match_rate),
                "form_mismatch_rate": float(form_mismatch_rate),
                "question_form": question_form,
                "allowed_forms": allowed_forms,
                "per_sample": form_matches
            }

        # 节点级别汇总
        all_sim_means = [v["mean"] for v in results["A1_sim_to_script"].values()]
        all_high_rates = [v["high_align_rate"] for v in results["A1_sim_to_script"].values()]
        all_low_rates = [v["low_align_rate"] for v in results["A1_sim_to_script"].values()]

        all_form_match_rates = [v["form_match_rate"] for v in results["A2_form_match_rate"].values()]
        all_form_mismatch_rates = [v["form_mismatch_rate"] for v in results["A2_form_match_rate"].values()]

        results["A1_sim_to_script"]["_summary"] = {
            "avg_mean": float(np.mean(all_sim_means)),
            "avg_high_align_rate": float(np.mean(all_high_rates)),
            "avg_low_align_rate": float(np.mean(all_low_rates))
        }

        results["A2_form_match_rate"]["_summary"] = {
            "avg_form_match_rate": float(np.mean(all_form_match_rates)),
            "avg_form_mismatch_rate": float(np.mean(all_form_mismatch_rates))
        }

        return results

    def _calculate_metric_b(self, node_groups: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """指标B: 重复度与有效信息量"""
        results = {}

        for node_id, items in node_groups.items():
            # 按意图分组
            intent_groups = defaultdict(list)
            for item in items:
                intent_groups[item['intent']].append(item['user_text'])

            node_results = {}
            for intent, texts in intent_groups.items():
                if len(texts) < 2:
                    node_results[intent] = {
                        "near_dup_rate": 0.0,
                        "p95_nn": 0.0,
                        "mean_nn": 0.0,
                        "sample_count": len(texts)
                    }
                    continue

                # 计算嵌入
                embeddings = self.acceptance._get_embeddings(texts)

                # 计算最近邻相似度
                nn_scores = []
                for i, emb in enumerate(embeddings):
                    other_emb = np.delete(embeddings, i, axis=0)
                    sims = np.dot(emb, other_emb.T)
                    nn_scores.append(np.max(sims))

                nn_scores = np.array(nn_scores)

                # 近重复判定阈值 0.95
                near_dups = nn_scores >= 0.95
                near_dup_rate = np.mean(near_dups)

                node_results[intent] = {
                    "near_dup_rate": float(near_dup_rate),
                    "p95_nn": float(np.percentile(nn_scores, 95)),
                    "mean_nn": float(np.mean(nn_scores)),
                    "sample_count": len(texts)
                }

            results[node_id] = node_results

        return results

    def _calculate_metric_c(self, node_groups: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """指标C: 同节点内可分性"""
        results = {}

        for node_id, items in node_groups.items():
            node_result = {}

            # Silhouette系数
            if HAS_SKLEARN:
                texts = [i['user_text'] for i in items]
                labels = [i['intent'] for i in items]
                unique_labels = list(set(labels))

                # 检查每个意图至少有2个样本
                label_counts = Counter(labels)
                can_calculate = (len(unique_labels) >= 2 and
                                 all(cnt >= 2 for cnt in label_counts.values()))

                if can_calculate:
                    try:
                        embeddings = self.acceptance._get_embeddings(texts)
                        sil_score = silhouette_score(embeddings, labels, metric='cosine')
                    except Exception:
                        sil_score = None
                else:
                    sil_score = None
            else:
                sil_score = None
                print("Sklearn未安装，跳过Silhouette计算")

            node_result["C1_silhouette"] = float(sil_score) if sil_score is not None else None

            # 安全间隔 P10(Δ)
            intent_groups = defaultdict(list)
            for item in items:
                intent_groups[item['intent']].append(item['user_text'])

            # 计算各意图质心
            centroids = {}
            for intent, texts in intent_groups.items():
                if texts:
                    embeds = self.acceptance._get_embeddings(texts)
                    centroids[intent] = np.mean(embeds, axis=0)

            # 计算每个样本的Δ
            deltas = []
            for item in items:
                intent = item['intent']
                if intent not in centroids:
                    continue

                embed = self.acceptance._get_embeddings([item['user_text']])[0]
                true_centroid = centroids[intent]

                # 到正确质心的相似度
                sim_true = np.dot(embed, true_centroid)

                # 到其他质心的最大相似度
                other_sims = []
                for other_intent, other_centroid in centroids.items():
                    if other_intent != intent:
                        other_sims.append(np.dot(embed, other_centroid))

                if other_sims:
                    delta = sim_true - max(other_sims)
                    deltas.append(delta)

            if deltas:
                p10_delta = np.percentile(deltas, 10)
            else:
                p10_delta = 0.0

            node_result["C2_p10_delta"] = float(p10_delta)
            node_result["C2_delta_stats"] = {
                "min": float(np.min(deltas)) if deltas else 0.0,
                "mean": float(np.mean(deltas)) if deltas else 0.0,
                "max": float(np.max(deltas)) if deltas else 0.0
            }

            results[node_id] = node_result

        return results

    def _calculate_metric_d(self, flat_data: List[Dict]) -> Dict[str, Any]:
        """指标D: 复杂度覆盖"""
        scores = [self.acceptance._calc_complexity_score(i['user_text']) for i in flat_data]

        # 分类：简单(<=1), 复杂(>=2)，目标比例 4:6
        simple = sum(1 for s in scores if s <= 1)
        complex_ = sum(1 for s in scores if s >= 2)

        total = len(scores)

        return {
            "D1_complexity_distribution": {
                "simple_count": simple,
                "simple_rate": float(simple / total) if total > 0 else 0,
                "complex_count": complex_,
                "complex_rate": float(complex_ / total) if total > 0 else 0,
                "target_simple_rate": 0.4,
                "target_complex_rate": 0.6,
                "total_samples": total,
                "score_distribution": dict(Counter(scores))
            }
        }


def load_data_from_excel(file_path: str) -> List[Dict[str, Any]]:
    """
    从Excel/TSV文件加载数据

    支持的数据格式:
    - TSV格式: Number, 节点, 意图, 意图类别, 机器人消息, 示例, ...
    - 样本在"示例"列中，格式: "1、xxx\n2、xxx\n3、xxx..."
    """
    # 先尝试按TSV读取（Excel后缀但实际是TSV格式）
    try:
        df = pd.read_csv(file_path, sep='\t')
    except Exception as e:
        # 如果失败，尝试按Excel读取
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
        except Exception as e2:
            raise ValueError(f"无法读取文件，请确保是有效的Excel或TSV格式: {e}, {e2}")

    # 检查列名
    # 支持两种格式:
    # 格式1: Number, 节点, 意图, 意图类别, 机器人消息, 示例
    # 格式2: 节点, 意图, AI话术, 样本1, 样本2, ...
    if '机器人消息' in df.columns and '示例' in df.columns:
        # 格式1: 新的验收数据格式
        data = []
        for _, row in df.iterrows():
            node_id = str(row.get('节点', row.get('Number', '')))
            reply_text = str(row['机器人消息'])
            intent = str(row['意图'])

            # 解析"示例"列中的样本
            examples_text = str(row['示例'])
            samples = []

            # 格式: "1、xxx\n2、xxx\n3、xxx..."
            lines = examples_text.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # 移除前缀 "1、" 或 "1." 等
                match = re.match(r'^\d+[、.]?\s*(.+)', line)
                if match:
                    samples.append(match.group(1))
                elif line:
                    samples.append(line)

            if samples:
                data.append({
                    'node_id': node_id,
                    'reply_text': reply_text,
                    'intent': intent,
                    'samples': samples
                })
        return data

    # 检查格式2列名
    elif all(col in df.columns for col in ['节点', '意图', 'AI话术']):
        # 格式2: 旧格式
        data = []
        for _, row in df.iterrows():
            node_id = str(row['节点'])
            reply_text = str(row['AI话术'])
            intent = str(row['意图'])

            # 收集所有生成的样本
            samples = []
            for col in df.columns:
                if col not in ['节点', 'AI话术', '意图'] and pd.notna(row[col]):
                    sample = str(row[col]).strip()
                    if sample:
                        samples.append(sample)

            if samples:
                data.append({
                    'node_id': node_id,
                    'reply_text': reply_text,
                    'intent': intent,
                    'samples': samples
                })

        return data
    else:
        raise ValueError(f"无法识别数据格式。支持的列名组合:\n"
                         f"  格式1: Number, 节点, 意图, 意图类别, 机器人消息, 示例\n"
                         f"  格式2: 节点, 意图, AI话术, 样本1~样本30\n"
                         f"实际列名: {df.columns.tolist()}")


def print_results(results: Dict[str, Any]):
    """打印结果"""
    print("\n" + "="*60)
    print("数据验收指标计算结果")
    print("="*60)

    summary = results.get('summary', {})
    print(f"\n数据概览:")
    print(f"  总样本数: {summary.get('total_samples', 0)}")
    print(f"  节点数: {summary.get('total_nodes', 0)}")

    # 主要指标汇总表
    print("\n" + "-"*60)
    print("主要指标汇总表")
    print("-"*60)

    metrics = results['metrics']

    # 指标A汇总
    a1_summary = metrics['A']['A1_sim_to_script'].get('_summary', {})
    a2_summary = metrics['A']['A2_form_match_rate'].get('_summary', {})
    high_align = a1_summary.get('avg_high_align_rate', 0) * 100
    low_align = a1_summary.get('avg_low_align_rate', 0) * 100
    form_match = a2_summary.get('avg_form_match_rate', 0) * 100

    # 指标B汇总 - 计算平均近重复率
    b_data = metrics['B']
    all_near_dup_rates = []
    for node_id, intents in b_data.items():
        for intent, m in intents.items():
            if m['sample_count'] > 0:
                all_near_dup_rates.append(m['near_dup_rate'])
    avg_near_dup = sum(all_near_dup_rates) / len(all_near_dup_rates) * 100 if all_near_dup_rates else 0

    # 指标C汇总 - 平均 Silhouette 和 P10(Δ)
    c_data = metrics['C']
    sil_scores = []
    p10_deltas = []
    for node_id, m in c_data.items():
        sil = m.get('C1_silhouette')
        if sil is not None:
            sil_scores.append(sil)
        p10_deltas.append(m.get('C2_p10_delta', 0))
    avg_sil = sum(sil_scores) / len(sil_scores) if sil_scores else 0
    avg_p10 = sum(p10_deltas) / len(p10_deltas) if p10_deltas else 0

    # 指标D汇总
    d_data = metrics['D']['D1_complexity_distribution']
    simple_rate = d_data.get('simple_rate', 0) * 100
    complex_rate = d_data.get('complex_rate', 0) * 100

    # 打印表格
    print("\n" + "┌" + "─"*80 + "┐")
    print("│" + " "*80 + "│")

    def print_row(label, value, threshold, status):
        status_str = "✅" if status else "❌"
        print(f"│ {label:<28} {value:>15} [门槛: {threshold:>10}] {status_str:>8} │")

    print_row("A1 高对齐率 (≥0.7)", f"{high_align:.1f}%", "≥70%", high_align >= 70)
    print_row("A1 低对齐率 (<0.5)", f"{low_align:.1f}%", "≤20%", low_align <= 20)
    print_row("A2 话术形态匹配率", f"{form_match:.1f}%", "≥80%", form_match >= 80)
    print_row("B 语义近重复率", f"{avg_near_dup:.1f}%", "≤2%", avg_near_dup <= 2)
    print_row("C1 Silhouette系数", f"{avg_sil:.3f}", "≥0.35", avg_sil >= 0.35)
    print_row("C2 P10(Δ) 安全间隔", f"{avg_p10:.3f}", "≥0.03", avg_p10 >= 0.03)
    print_row("D 简单样本占比", f"{simple_rate:.1f}%", "40%", 35 <= simple_rate <= 45)
    print_row("D 复杂样本占比", f"{complex_rate:.1f}%", "60%", 55 <= complex_rate <= 65)

    print("│" + " "*80 + "│")
    print("└" + "─"*80 + "┘")

    # 指标A: 脚本对齐度
    print("\n" + "-"*60)
    print("指标A: 脚本对齐度")
    print("-"*60)

    a1 = results['metrics']['A']['A1_sim_to_script']
    a2 = results['metrics']['A']['A2_form_match_rate']

    if '_summary' in a1:
        print("\nA1 回复-话术相关性 (汇总):")
        print(f"  平均相关度: {a1['_summary']['avg_mean']:.4f}")
        print(f"  平均高对齐率(≥0.7): {a1['_summary']['avg_high_align_rate']*100:.2f}%")
        print(f"  平均低对齐率(<0.5): {a1['_summary']['avg_low_align_rate']*100:.2f}%")

    if '_summary' in a2:
        print("\nA2 话术形态匹配率 (汇总):")
        print(f"  平均匹配率: {a2['_summary']['avg_form_match_rate']*100:.2f}%")
        print(f"  平均不匹配率: {a2['_summary']['avg_form_mismatch_rate']*100:.2f}%")

    # 节点详情
    print("\n节点详情:")
    for node_id in a1:
        if node_id == '_summary':
            continue
        print(f"\n  节点 {node_id}:")
        print(f"    A1 - 均值: {a1[node_id]['mean']:.4f}, 高对齐: {a1[node_id]['high_align_rate']*100:.1f}%, 低对齐: {a1[node_id]['low_align_rate']*100:.1f}%")
        print(f"    A2 - 匹配率: {a2[node_id]['form_match_rate']*100:.1f}%, 话术形态: {a2[node_id]['question_form']}")

    # 指标B: 重复度
    print("\n" + "-"*60)
    print("指标B: 重复度与有效信息量")
    print("-"*60)
    b = results['metrics']['B']
    for node_id, intents in b.items():
        print(f"\n  节点 {node_id}:")
        for intent, metrics in intents.items():
            print(f"    意图 {intent}: 近重复率={metrics['near_dup_rate']*100:.2f}%, P95(nn)={metrics['p95_nn']:.4f}")

    # 指标C: 可分性
    print("\n" + "-"*60)
    print("指标C: 同节点内可分性")
    print("-"*60)
    c = results['metrics']['C']
    for node_id, metrics in c.items():
        print(f"\n  节点 {node_id}:")
        if metrics.get('C1_silhouette') is not None:
            print(f"    C1 Silhouette系数: {metrics['C1_silhouette']:.4f}")
        print(f"    C2 P10(Δ): {metrics['C2_p10_delta']:.4f}")

    # 指标D: 复杂度
    print("\n" + "-"*60)
    print("指标D: 复杂度覆盖")
    print("-"*60)
    d = results['metrics']['D']['D1_complexity_distribution']
    print(f"  简单(≤1): {d['simple_count']} ({d['simple_rate']*100:.1f}%) [目标: 40%]")
    print(f"  复杂(≥2): {d['complex_count']} ({d['complex_rate']*100:.1f}%) [目标: 60%]")

    print("\n" + "="*60)


def save_results(results: Dict[str, Any], output_path: str):
    """保存结果到JSON文件"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="数据验收指标计算脚本")
    parser.add_argument("--input", "-i", required=True, help="输入Excel文件路径")
    parser.add_argument("--output", "-o", default="acceptance_results.json", help="输出JSON文件路径")
    parser.add_argument("--use-embedding", action="store_true", help="使用本地sentence-transformers嵌入模型")
    parser.add_argument("--use-api", action="store_true", help="使用API调用嵌入模型")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5",
                        help="本地嵌入模型名称")
    parser.add_argument("--api-model", default="qwen3", choices=["openai", "qwen3"],
                        help="API嵌入模型: openai(2048维) 或 qwen3(512维)")

    args = parser.parse_args()

    # 加载数据
    print(f"加载数据: {args.input}")
    data = load_data_from_excel(args.input)

    # 计算指标
    calculator = MetricCalculator(
        use_embedding_model=args.use_embedding,
        use_api=args.use_api,
        model_name=args.model,
        api_model=args.api_model
    )
    results = calculator.calculate(data)

    # 打印结果
    print_results(results)

    # 保存结果
    save_results(results, args.output)
