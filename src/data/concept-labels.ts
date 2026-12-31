// 图谱用的短标签：长标题在图上必然压字，节点只显示这个。
// 新增卡片时补一行；缺了会自动退回标题前 12 个字。
export const CONCEPT_LABELS: Record<number, string> = {
  1: 'Prompt', 2: 'Token', 3: 'LLM', 4: 'Embedding', 5: 'Temperature',
  6: 'RAG', 7: 'Attention', 8: 'Transformer', 9: 'Fine-tuning', 10: 'Agent',
  11: '思维链 CoT', 12: 'Function Calling', 13: 'MCP', 14: 'Context Window', 15: 'Tokenization',
  16: '流式输出', 17: '结构化输出', 18: '幻觉', 19: '提示注入',
  20: 'MoE 专家混合', 21: '量化', 22: 'KV Cache', 23: '投机解码', 24: 'LoRA',
  25: '知识蒸馏', 26: 'RoPE', 27: 'RLHF / DPO', 28: 'GRPO', 29: 'FlashAttention',
  30: 'GQA', 31: 'PagedAttention', 32: '前缀缓存', 33: '模型评测', 34: '混合精度',
  35: '分布式训练', 36: '向量检索 ANN', 37: '重排序', 38: '语义缓存', 39: '模型路由',
  40: '分块预填充', 41: 'P/D 分离', 42: '解码策略', 43: 'Attention Sink', 44: '提示压缩',
  45: '推理时计算', 46: '状态空间模型', 47: 'MLA', 48: '模型合并', 49: 'LoRA 合并',
  50: '长上下文外推', 51: '叠加态与 SAE', 52: '文本水印', 53: '灾难性遗忘', 54: '激活引导',
  55: '混合检索', 56: 'KV Cache 量化', 57: '置信度标定', 58: '激活量化', 59: '2:4 剪枝',
  60: 'Matryoshka', 61: '约束解码', 62: '上下文压缩', 63: '语料去重', 64: '双下降',
  65: '晚期交互', 66: '差分隐私 DP-SGD', 67: 'Muon 优化器', 68: '向量量化', 69: 'Split-K 解码',
  70: 'Ring Attention', 71: '梯度重算', 72: 'KV 驱逐', 73: '梯度尖峰', 74: '中文 tokenizer',
  75: '奖励过优化', 76: 'Adam warmup', 77: 'QK-norm', 78: 'FP8 缩放', 79: '模型坍缩',
  80: '序列打包', 81: '临界批大小', 82: 'Pre-LN / Post-LN', 83: '解耦权重衰减', 84: '涌现与指标',
  85: 'QAT / STE', 86: '批内负样本', 87: '模型编辑 ROME', 88: '算力最优配比', 89: 'BatchNorm vs LayerNorm',
  90: '元数据过滤', 91: 'Goodput', 92: '分块边界', 93: '裁判位置偏差', 94: 'WSD 调度',
  95: 'HNSW 度数', 96: 'MoE 负载均衡',
  118: '成员推断 MIA',
  125: 'logit softcap / z-loss', 126: 'RMSNorm',
  127: 'RLVR pass@k 边界', 128: '整流流 reflow',
};

