#!/usr/bin/env python3
"""
测试 PG19 数据集的困惑度 (Perplexity, PPL)

Usage:
    python test_pg19_ppl.py [--dataset-path <path>] [--server-url <url>] [--max-samples <n>]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import requests
from datasets import load_from_disk, load_dataset
from transformers import AutoTokenizer


# 支持的模型别名映射
MODEL_ALIASES = {
    "kimi-linear": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
    "kimi": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
    "qwen3-next": "/data/Qwen3-Next-80B-A3B-Instruct",
    "qwen3": "/data/Qwen3-30B-A3B-Instruct-2507",
    "qwen": "Qwen/Qwen3-Next-80B-A3B-Instruct",
}


def resolve_model_id(model_id_or_alias: str = None) -> str:
    """
    解析模型 ID 或别名
    
    Args:
        model_id_or_alias: 模型 ID 或别名
    
    Returns:
        解析后的模型 ID
    """
    if not model_id_or_alias:
        return None
    
    # 检查是否是别名
    if model_id_or_alias.lower() in MODEL_ALIASES:
        resolved = MODEL_ALIASES[model_id_or_alias.lower()]
        print(f"Using model alias '{model_id_or_alias}' -> {resolved}")
        return resolved
    
    # 直接返回模型 ID
    return model_id_or_alias


def load_pg19_data(dataset_path: str = "./pg19_data", max_samples: int = None, sample_indices: List[int] = None):
    """
    加载 PG19 数据集
    
    Args:
        dataset_path: 数据集路径
        max_samples: 最大样本数（None 表示使用全部，如果指定了 sample_indices 则忽略）
        sample_indices: 要加载的样本索引列表（如果指定，则只加载这些索引的样本）
    
    Returns:
        数据集对象
    """
    print(f"Loading PG19 dataset from {dataset_path}...")
    
    # 检查是否是本地保存的数据集
    if os.path.exists(dataset_path) and os.path.isdir(dataset_path):
        try:
            dataset = load_from_disk(dataset_path)
            print(f"✅ Loaded dataset from disk")
        except:
            print(f"⚠️  Cannot load from disk, trying to load from HuggingFace...")
            dataset = load_dataset("emozilla/pg19-test", trust_remote_code=True)
            if hasattr(dataset, 'keys') and 'test' in dataset:
                dataset = dataset['test']
    else:
        # 从 HuggingFace 加载
        print(f"Loading from HuggingFace...")
        dataset = load_dataset("emozilla/pg19-test", trust_remote_code=True)
        if hasattr(dataset, 'keys') and 'test' in dataset:
            dataset = dataset['test']
    
    print(f"Dataset size: {len(dataset)}")
    
    # 如果指定了样本索引，使用指定的索引
    if sample_indices is not None and len(sample_indices) > 0:
        # 验证索引有效性
        valid_indices = [idx for idx in sample_indices if 0 <= idx < len(dataset)]
        if len(valid_indices) != len(sample_indices):
            invalid = [idx for idx in sample_indices if idx not in valid_indices]
            print(f"⚠️  Warning: Invalid sample indices {invalid}, dataset size is {len(dataset)}")
        if valid_indices:
            dataset = dataset.select(valid_indices)
            print(f"Using {len(dataset)} specified samples: {valid_indices}")
        else:
            print(f"❌ No valid sample indices provided")
            return None
    elif max_samples and max_samples > 0:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Using {len(dataset)} samples")
    
    return dataset


def get_text_from_sample(sample: Dict[str, Any]) -> str:
    """
    从样本中提取文本
    
    Args:
        sample: 数据集样本
    
    Returns:
        文本字符串
    """
    # 尝试不同的可能字段名
    possible_keys = ['text', 'content', 'passage', 'book_text', 'article']
    
    for key in possible_keys:
        if key in sample:
            text = sample[key]
            if isinstance(text, str):
                return text
    
    # 如果没有找到，尝试获取第一个字符串字段
    for key, value in sample.items():
        if isinstance(value, str) and len(value) > 100:  # 假设文本长度 > 100
            return value
    
    # 如果还是没找到，返回所有字段的字符串表示
    return str(sample)


def calculate_ppl_vllm(texts: List[str], server_url: str = "http://localhost:8000", 
                       model_id: str = None, batch_size: int = 1, max_length: int = None):
    """
    使用 vLLM 服务器获取所有 token 的 logprobs
    
    参考标准的 perplexity 计算方法：
    - 获取每个 token 的对数概率
    - 返回所有 token 的 logprobs，供外部处理
    
    Args:
        texts: 文本列表
        server_url: vLLM 服务器 URL
        model_id: 模型 ID（如果为 None，会自动获取）
        batch_size: 批处理大小（未使用，保留用于未来扩展）
        max_length: 最大文本长度（None 表示不限制，处理完整文本）
    
    Returns:
        每个样本的 logprobs 列表（List[List[float]]），None 表示失败
    """
    # 获取模型 ID
    if not model_id:
        try:
            response = requests.get(f"{server_url}/v1/models", timeout=5)
            if response.status_code == 200:
                data = response.json()
                if 'data' in data and len(data['data']) > 0:
                    model_id = data['data'][0].get('id')
                    print(f"Using model: {model_id}")
        except Exception as e:
            print(f"❌ Error getting model ID: {e}")
            return None
    
    if not model_id:
        print("❌ Cannot determine model ID")
        return None
    
    print(f"\nGetting logprobs for {len(texts)} texts...")
    print(f"Server: {server_url}")
    print(f"Model: {model_id}")
    if max_length:
        print(f"Max text length: {max_length} characters (will truncate if longer)")
    else:
        print(f"Processing full text (no length limit)")
    
    all_logprobs = []  # 存储每个样本的所有 logprobs
    
    for i, text in enumerate(texts):
        if (i + 1) % 10 == 0:
            print(f"Processing {i + 1}/{len(texts)}...")
        
        try:
            # 处理整个长文本
            text_length = len(text)
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  Sample {i+1}: text length = {text_length} characters")
            
            # 如果设置了最大长度，则截断；否则使用完整文本
            if max_length and text_length > max_length:
                text_to_process = text[:max_length]
                if (i + 1) % 5 == 0 or i == 0:
                    print(f"    Truncated to {max_length} characters")
            else:
                text_to_process = text
            
            # 使用 logprobs 来计算困惑度
            # vLLM API: 使用 echo=True 来获取 prompt 的 logprobs
            url = f"{server_url}/v1/completions"
            payload = {
                "model": model_id,
                "prompt": text_to_process,
                "max_tokens": 1,  # 生成1个token以触发计算
                "logprobs": 1,  # 获取 logprobs
                "echo": True,  # 回显 prompt，这样可以得到 prompt tokens 的 logprobs
                "temperature": 0,  # 使用确定性采样
            }
            
            response = requests.post(url, json=payload, timeout=30000)  # 增加超时时间以处理长文本
            
            if response.status_code == 200:
                data = response.json()
                
                # 提取 logprobs
                if 'choices' in data and len(data['choices']) > 0:
                    choice = data['choices'][0]
                    
                    # 获取 logprobs 信息
                    logprobs = choice.get('logprobs', {})
                    
                    # token_logprobs 包含每个 token 的对数概率
                    # 注意：第一个 token 通常是 None（因为它是 prompt 的开始）
                    token_logprobs = logprobs.get('token_logprobs', [])
                    
                    if token_logprobs:
                        # 过滤掉 None 值（通常是第一个 token）
                        valid_logprobs = [lp for lp in token_logprobs if lp is not None]
                        
                        if len(valid_logprobs) > 0:
                            # 直接返回所有 logprobs，不在这里计算 PPL
                            all_logprobs.append(valid_logprobs)
                            
                            if (i + 1) % 5 == 0 or i == 0:
                                print(f"  Sample {i+1}: Got {len(valid_logprobs)} token logprobs")
                        else:
                            print(f"⚠️  No valid logprobs for sample {i+1} (all None)")
                            all_logprobs.append(None)
                    else:
                        # 尝试从 prompt_logprobs 获取
                        prompt_logprobs = logprobs.get('prompt_logprobs', [])
                        if prompt_logprobs:
                            valid_logprobs = [lp for lp in prompt_logprobs if lp is not None]
                            if len(valid_logprobs) > 0:
                                # 直接返回所有 logprobs
                                all_logprobs.append(valid_logprobs)
                                
                                if (i + 1) % 5 == 0 or i == 0:
                                    print(f"  Sample {i+1}: Got {len(valid_logprobs)} token logprobs (from prompt_logprobs)")
                            else:
                                print(f"⚠️  No valid prompt_logprobs for sample {i+1}")
                                all_logprobs.append(None)
                        else:
                            print(f"⚠️  No logprobs available for sample {i+1}")
                            all_logprobs.append(None)
                else:
                    print(f"⚠️  No choices in response for sample {i+1}")
                    all_logprobs.append(None)
            else:
                print(f"⚠️  Error for sample {i+1}: {response.status_code}")
                print(f"Response: {response.text[:200]}")
                all_logprobs.append(None)
        
        except requests.exceptions.Timeout:
            print(f"⚠️  Timeout for sample {i+1}")
            all_logprobs.append(None)
        except Exception as e:
            print(f"❌ Error processing sample {i+1}: {e}")
            import traceback
            traceback.print_exc()
            all_logprobs.append(None)
        
        # 添加小延迟避免过载
        time.sleep(0.1)
    
    # 返回所有 logprobs（包括 None）
    valid_logprobs = [lp for lp in all_logprobs if lp is not None]
    
    if valid_logprobs:
        total_tokens = sum(len(lp) for lp in valid_logprobs)
        print(f"\n✅ Got logprobs for {len(valid_logprobs)}/{len(texts)} samples")
        print(f"Total tokens: {total_tokens}")
        return all_logprobs  # 返回所有结果（包括 None）
    else:
        print(f"\n❌ No valid logprobs obtained")
        return None


def main():
    parser = argparse.ArgumentParser(description="Test PG19 dataset perplexity")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="./pg19_data",
        help="Path to PG19 dataset",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default="http://localhost:8000",
        help="vLLM server URL",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model ID or alias (auto-detected if not specified). Supported aliases: kimi-linear, kimi, qwen3-next, qwen3, qwen",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10,
        help="Maximum number of samples to test (default: 10, ignored if --sample-indices is specified)",
    )
    parser.add_argument(
        "--sample-indices",
        type=str,
        default=None,
        help="Comma-separated list of sample indices to test (e.g., '0,5,10' or '0-5' for range). Overrides --max-samples.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./ppl_results.json",
        help="Output file for results",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum text length in characters (None = no limit, process full text)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=2048,
        help="Chunk size in tokens for calculating average PPL (default: 2048)",
    )
    parser.add_argument(
        "--verbose-tokens",
        action="store_true",
        help="Output detailed information for each token (default: False)",
    )
    parser.add_argument(
        "--concatenate",
        action="store_true",
        help="Concatenate all samples into one long text before calculating PPL (default: False)",
    )
    parser.add_argument(
        "--separator",
        type=str,
        default="\\n\\n",
        help="Separator between samples when concatenating (default: \\n\\n, use '\\n' for single newline)",
    )
    parser.add_argument(
        "--duplicate-first-at-start",
        action="store_true",
        help="When concatenating, duplicate the first document at the beginning (default: False)",
    )
    parser.add_argument(
        "--duplicate-first-at-middle",
        action="store_true",
        help="When concatenating, duplicate the first document at the middle position (default: False)",
    )
    
    args = parser.parse_args()
    
    # 解析样本索引
    sample_indices = None
    if args.sample_indices:
        try:
            indices = []
            for part in args.sample_indices.split(','):
                part = part.strip()
                if '-' in part:
                    # 处理范围，如 "0-5"
                    start, end = part.split('-')
                    indices.extend(range(int(start.strip()), int(end.strip()) + 1))
                else:
                    # 处理单个索引
                    indices.append(int(part))
            sample_indices = sorted(set(indices))  # 去重并排序
            print(f"Specified sample indices: {sample_indices}")
        except Exception as e:
            print(f"❌ Error parsing sample indices: {e}")
            print(f"   Expected format: '0,5,10' or '0-5' or '0,5-10,20'")
            return 1
    
    print("=" * 60)
    print("PG19 Perplexity Test")
    print("=" * 60)
    
    # 加载数据集
    try:
        dataset = load_pg19_data(args.dataset_path, args.max_samples, sample_indices)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("\nMake sure you have downloaded the dataset first:")
        print("  python download_pg19.py --output-dir ./pg19_data")
        return 1
    
    # 提取文本
    print(f"\nExtracting texts from dataset...")
    texts = []
    # 记录原始索引（用于显示）
    if sample_indices:
        original_indices = sample_indices
    else:
        # 如果没有指定索引，使用顺序索引
        original_indices = list(range(len(dataset)))
    
    for idx, sample in enumerate(dataset):
        original_idx = original_indices[idx] if idx < len(original_indices) else idx
        text = get_text_from_sample(sample)
        if text and len(text.strip()) > 0:
            texts.append(text)
        else:
            print(f"⚠️  Sample {original_idx} has no valid text")
    
    print(f"✅ Extracted {len(texts)} valid texts")
    
    if len(texts) == 0:
        print("❌ No valid texts found")
        return 1
    
    # 如果启用了拼接选项，将所有文本拼接在一起
    num_original_samples = len(texts)  # 保存原始样本数
    last_document_text = None  # 保存最后一个文档的文本（用于concatenate模式下的单独计算）
    last_document_char_start = None  # 最后一个文档在拼接文本中的字符起始位置
    if args.concatenate:
        # 处理分隔符（支持转义字符）
        separator = args.separator
        if separator == "\\n\\n":
            separator = "\n\n"
        elif separator == "\\n":
            separator = "\n"
        elif separator == "\\t":
            separator = "\t"
        
        # 保存第一个文档的文本（将被移到末尾），并计算其在拼接文本中的起始位置
        if texts:
            # 第一个文档将被移到末尾，所以保存第一个文档
            last_document_text = texts[0]
            # 重新排序：将第一个文档移到末尾
            texts_reordered = texts[1:] + [texts[0]]
            
            # 如果启用了在开头复制第一个文档的选项
            if args.duplicate_first_at_start:
                # 在开头添加第一个文档的副本
                texts_reordered = [texts[0]] + texts_reordered
            
            # 如果启用了在中间复制第一个文档的选项
            if args.duplicate_first_at_middle:
                # 计算中间位置（在现有文档的中间插入）
                middle_pos = len(texts_reordered) // 2
                # 在中间位置插入第一个文档的副本
                texts_reordered = texts_reordered[:middle_pos] + [texts[0]] + texts_reordered[middle_pos:]
            
            # 计算最后一个文档（原来的第一个）之前的文本长度（包括分隔符）
            texts_before_last = texts_reordered[:-1]
            if texts_before_last:
                last_document_char_start = len(separator.join(texts_before_last)) + len(separator)
            else:
                last_document_char_start = 0
        else:
            texts_reordered = texts
        
        print(f"\n{'='*60}")
        print(f"Concatenating {num_original_samples} texts with separator: {repr(separator)}")
        duplicate_info = []
        if args.duplicate_first_at_start:
            duplicate_info.append("at start")
        if args.duplicate_first_at_middle:
            duplicate_info.append("at middle")
        if duplicate_info:
            print(f"  (First document duplicated {', '.join(duplicate_info)}, then placed at the end)")
        else:
            print(f"  (First document will be placed at the end)")
        print(f"{'='*60}")
        concatenated_text = separator.join(texts_reordered)
        texts = [concatenated_text]  # 替换为单个拼接后的文本
        print(f"✅ Concatenated {num_original_samples} samples into 1 long text")
        if last_document_char_start is not None:
            print(f"   Last document starts at character position: {last_document_char_start:,}")
        original_indices = [f"concatenated({num_original_samples} samples)"]  # 更新索引显示
    
    # 加载 tokenizer 来计算实际的 token 数量
    print(f"\nLoading tokenizer...")
    try:
        # 从服务器获取模型信息来确定 tokenizer
        model_id = args.model_id
        # 解析模型别名
        if model_id:
            model_id = resolve_model_id(model_id)
        
        if not model_id:
            response = requests.get(f"{args.server_url}/v1/models", timeout=5)
            if response.status_code == 200:
                data = response.json()
                if 'data' in data and len(data['data']) > 0:
                    model_id = data['data'][0].get('id')
        
        if model_id:
            print(f"Using model: {model_id}")
            # 尝试加载对应的 tokenizer
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                print(f"✅ Loaded tokenizer: {tokenizer.__class__.__name__}")
                use_tokenizer = True
            except Exception as e:
                print(f"⚠️  Cannot load tokenizer from model: {e}")
                print(f"    Will use character-based estimation instead")
                use_tokenizer = False
        else:
            print(f"⚠️  Cannot determine model ID, using character-based estimation")
            use_tokenizer = False
    except Exception as e:
        print(f"⚠️  Error loading tokenizer: {e}")
        print(f"    Will use character-based estimation instead")
        use_tokenizer = False
    
    # 显示每个样本的长度
    is_concatenated = args.concatenate and len(texts) == 1
    if is_concatenated:
        print(f"\nConcatenated text length:")
    else:
        print(f"\nSample lengths:")
    
    text_lengths = []
    token_counts = []
    
    for i, text in enumerate(texts):
        text_len = len(text)
        text_lengths.append(text_len)
        
        if use_tokenizer:
            # 使用实际的 tokenizer
            tokens = tokenizer.encode(text, add_special_tokens=False)
            token_count = len(tokens)
            token_counts.append(token_count)
            if is_concatenated:
                print(f"  Length: {text_len:,} chars, {token_count:,} tokens")
            else:
                print(f"  Sample {i+1:3d}: {text_len:8d} chars, {token_count:8d} tokens")
        else:
            # 估算token数量（大约4个字符=1个token）
            estimated_tokens = text_len // 4
            token_counts.append(estimated_tokens)
            if is_concatenated:
                print(f"  Length: {text_len:,} chars, ~{estimated_tokens:,} tokens (estimated)")
            else:
                print(f"  Sample {i+1:3d}: {text_len:8d} chars, ~{estimated_tokens:6d} tokens (estimated)")
    
    # 显示统计信息（只有多个样本时才显示统计信息）
    if not is_concatenated and len(text_lengths) > 1:
        print(f"\nCharacter length statistics:")
        print(f"  Min length: {min(text_lengths):,} characters")
        print(f"  Max length: {max(text_lengths):,} characters")
        print(f"  Mean length: {np.mean(text_lengths):,.0f} characters")
        print(f"  Median length: {np.median(text_lengths):,.0f} characters")
        
        if token_counts:
            print(f"\nToken count statistics:")
            print(f"  Min tokens: {min(token_counts):,}")
            print(f"  Max tokens: {max(token_counts):,}")
            print(f"  Mean tokens: {np.mean(token_counts):,.0f}")
            print(f"  Median tokens: {np.median(token_counts):,.0f}")
            print(f"  Total tokens: {sum(token_counts):,}")
    elif is_concatenated:
        # 拼接后的文本，显示总长度信息
        print(f"\nTotal length: {text_lengths[0]:,} characters, {token_counts[0]:,} tokens")
    
    # 显示文本预览
    if texts:
        if is_concatenated:
            print(f"\nConcatenated text preview (first 200 chars):")
        else:
            print(f"\nFirst sample preview (first 200 chars):")
        print(f"  {texts[0][:200]}...")
    
    # 获取 logprobs
    print(f"\n{'='*60}")
    print("Getting Logprobs")
    print(f"{'='*60}")
    
    # 解析模型 ID（如果提供了别名）
    resolved_model_id = resolve_model_id(args.model_id) if args.model_id else None
    all_logprobs = calculate_ppl_vllm(texts, args.server_url, resolved_model_id, 
                                     max_length=args.max_length)
    
    ppls = []  # 初始化 ppls 列表
    if all_logprobs:
        # 在外部按每 chunk_size 个 token 分块计算 PPL
        print(f"\n{'='*60}")
        print(f"Calculating Perplexity (chunk size: {args.chunk_size} tokens)")
        print(f"{'='*60}")
        
        chunk_size = args.chunk_size
        ppls = []
        total_tokens = 0
        total_nll = 0.0
        
        for i, logprobs in enumerate(all_logprobs):
            if logprobs is None:
                ppls.append(None)
                continue
            
            # 将 token 分成多个 chunk_size 大小的块
            chunk_ppls = []

            # 显示样本长度信息
            original_idx = original_indices[i] if i < len(original_indices) else i
            text_len = len(texts[i]) if i < len(texts) else 0
            if is_concatenated:
                print(f"\nConcatenated text: Length = {text_len:,} characters, Tokens = {len(logprobs):,}")
            else:
                print(f"\nSample {original_idx} (index {i+1}): Length = {text_len:,} characters, Tokens = {len(logprobs):,}")
            
            if args.verbose_tokens:
                print(f"Token-level logprobs and PPL:")
                
                # 输出每个token的信息
                for token_idx, logprob in enumerate(logprobs):
                    nll = -logprob
                    token_ppl = np.exp(nll)
                    print(f"  Token {token_idx:6d}: logprob={logprob:8.4f}, PPL={token_ppl:8.2f}")
            
            # 分块计算
            if is_concatenated:
                print(f"\nConcatenated text: Chunk-level PPL (chunk size: {chunk_size} tokens)")
            else:
                print(f"\nSample {original_idx} (index {i+1}): Chunk-level PPL (chunk size: {chunk_size} tokens)")
            for chunk_idx, chunk_start in enumerate(range(0, len(logprobs), chunk_size)):
                chunk_end = min(chunk_start + chunk_size, len(logprobs))
                chunk_logprobs = logprobs[chunk_start:chunk_end]
                
                # 计算这个块的 NLL 和 PPL
                chunk_nlls = [-lp for lp in chunk_logprobs]
                chunk_avg_nll = np.mean(chunk_nlls)
                chunk_ppl = np.exp(chunk_avg_nll)
                chunk_ppls.append(chunk_ppl)
                
                # 输出每个块的信息
                print(f"  Chunk {chunk_idx+1:3d} [{chunk_start:6d}:{chunk_end:6d}]: PPL = {chunk_ppl:8.2f} (tokens: {len(chunk_logprobs)})")
            
            # 计算所有块的平均 PPL
            if chunk_ppls:
                avg_ppl = np.mean(chunk_ppls)
                ppls.append(avg_ppl)
                
                # 也计算整体 PPL（所有 token 的平均）
                all_nlls = [-lp for lp in logprobs]
                overall_avg_nll = np.mean(all_nlls)
                overall_ppl = np.exp(overall_avg_nll)
                
                total_tokens += len(logprobs)
                total_nll += sum(all_nlls)
                
                # 输出汇总信息
                original_idx = original_indices[i] if i < len(original_indices) else i
                if is_concatenated:
                    print(f"\n  Concatenated text Summary:")
                else:
                    print(f"\n  Sample {original_idx} (index {i+1}) Summary:")
                print(f"    Chunk avg PPL = {avg_ppl:.2f}")
                print(f"    Overall PPL = {overall_ppl:.2f}")
                print(f"    Total tokens = {len(logprobs)}")
                print(f"    Number of chunks = {len(chunk_ppls)}")
            else:
                if is_concatenated:
                    print(f"⚠️  No valid chunks for concatenated text")
                else:
                    print(f"⚠️  No valid chunks for sample {i+1}")
                ppls.append(None)
        
        # 过滤掉 None 值
        valid_ppls = [p for p in ppls if p is not None]
        
        if valid_ppls:
            if is_concatenated:
                print(f"\n✅ Calculated perplexity for concatenated text")
            else:
                print(f"\n✅ Calculated perplexity for {len(valid_ppls)}/{len(texts)} samples")
            print(f"Total tokens processed: {total_tokens}")
            if total_tokens > 0:
                overall_ppl = np.exp(total_nll / total_tokens)
                print(f"Overall perplexity: {overall_ppl:.2f}")
            ppls = valid_ppls
        else:
            print(f"\n❌ No valid perplexity values calculated")
            return 1
        
        # 在concatenate模式下，从完整logprobs中提取最后一个文档（原来的第一个文档）的部分并计算PPL
        if is_concatenated and last_document_char_start is not None and all_logprobs and all_logprobs[0] is not None:
            print(f"\n{'='*60}")
            print("Last Document Perplexity (from concatenated context)")
            print("  Note: Last document is the original first document (moved to end)")
            print(f"{'='*60}")
            
            full_logprobs = all_logprobs[0]  # 完整的拼接文本的 logprobs
            full_text = texts[0]  # 完整的拼接文本
            
            # 使用 tokenizer 找到最后一个文档在 token 序列中的起始位置
            if use_tokenizer and last_document_char_start is not None:
                try:
                    # 对最后一个文档之前的文本进行 tokenize，得到 token 数量
                    text_before_last = full_text[:last_document_char_start]
                    tokens_before_last = tokenizer.encode(text_before_last, add_special_tokens=False)
                    last_doc_token_start = len(tokens_before_last)
                    
                    print(f"\nLast document starts at:")
                    print(f"  Character position: {last_document_char_start:,}")
                    print(f"  Token position: {last_doc_token_start:,}")
                    print(f"  Last document length: {len(last_document_text):,} characters")
                    
                    # 从完整的 logprobs 中提取最后一个文档的部分
                    if last_doc_token_start < len(full_logprobs):
                        last_doc_logprobs = full_logprobs[last_doc_token_start:]
                        print(f"  Last document tokens: {len(last_doc_logprobs):,}")
                        
                        # 每2048个token计算一次PPL
                        last_doc_chunk_size = 2048
                        print(f"\nLast document: Chunk-level PPL (chunk size: {last_doc_chunk_size} tokens)")
                        
                        last_doc_chunk_ppls = []
                        for chunk_idx, chunk_start in enumerate(range(0, len(last_doc_logprobs), last_doc_chunk_size)):
                            chunk_end = min(chunk_start + last_doc_chunk_size, len(last_doc_logprobs))
                            chunk_logprobs = last_doc_logprobs[chunk_start:chunk_end]
                            
                            # 计算这个块的 NLL 和 PPL
                            chunk_nlls = [-lp for lp in chunk_logprobs]
                            chunk_avg_nll = np.mean(chunk_nlls)
                            chunk_ppl = np.exp(chunk_avg_nll)
                            last_doc_chunk_ppls.append(chunk_ppl)
                            
                            # 输出每个块的信息（显示在完整序列中的绝对位置）
                            abs_chunk_start = last_doc_token_start + chunk_start
                            abs_chunk_end = last_doc_token_start + chunk_end
                            print(f"  Chunk {chunk_idx+1:3d} [token {abs_chunk_start:6d}:{abs_chunk_end:6d}]: PPL = {chunk_ppl:8.2f} (tokens: {len(chunk_logprobs)})")
                        
                        # 输出最后一个文档的汇总信息
                        if last_doc_chunk_ppls:
                            last_doc_avg_ppl = np.mean(last_doc_chunk_ppls)
                            last_doc_all_nlls = [-lp for lp in last_doc_logprobs]
                            last_doc_overall_ppl = np.exp(np.mean(last_doc_all_nlls))
                            
                            print(f"\n  Last Document Summary:")
                            print(f"    Chunk avg PPL = {last_doc_avg_ppl:.2f}")
                            print(f"    Overall PPL = {last_doc_overall_ppl:.2f}")
                            print(f"    Total tokens = {len(last_doc_logprobs)}")
                            print(f"    Number of chunks = {len(last_doc_chunk_ppls)}")
                            print(f"    Token range in full context: [{last_doc_token_start:,}:{last_doc_token_start + len(last_doc_logprobs):,}]")
                    else:
                        print(f"⚠️  Last document token start ({last_doc_token_start}) >= total tokens ({len(full_logprobs)})")
                except Exception as e:
                    print(f"⚠️  Error extracting last document logprobs: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print(f"⚠️  Cannot extract last document logprobs: tokenizer not available or invalid start position")
    
    if ppls:
        # 计算统计信息
        ppl_array = np.array(ppls)
        mean_ppl = np.mean(ppl_array)
        median_ppl = np.median(ppl_array)
        std_ppl = np.std(ppl_array)
        min_ppl = np.min(ppl_array)
        max_ppl = np.max(ppl_array)
        
        print(f"\n{'='*60}")
        print("Results")
        print(f"{'='*60}")
        
        # 如果是拼接后的单个样本，简化输出
        if is_concatenated and len(ppls) == 1:
            print(f"Concatenated text PPL: {mean_ppl:.2f}")
        else:
            print(f"Number of samples: {len(ppls)}")
            print(f"Mean PPL: {mean_ppl:.2f}")
            print(f"Median PPL: {median_ppl:.2f}")
            print(f"Std PPL: {std_ppl:.2f}")
            print(f"Min PPL: {min_ppl:.2f}")
            print(f"Max PPL: {max_ppl:.2f}")
        
        # 保存结果
        results = {
            "mean_ppl": float(mean_ppl),
            "median_ppl": float(median_ppl),
            "std_ppl": float(std_ppl),
            "min_ppl": float(min_ppl),
            "max_ppl": float(max_ppl),
            "num_samples": len(ppls),
            "ppls": [float(p) for p in ppls],
        }
        
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to {args.output}")
    else:
        print("\n❌ Failed to calculate perplexity")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

