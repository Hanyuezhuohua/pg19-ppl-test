# PG19 Perplexity Testing Tool

A comprehensive tool for testing perplexity (PPL) on the PG19 dataset using vLLM server.

## Features

- 📥 **Download PG19 Dataset**: Easy download from HuggingFace
- 📊 **Perplexity Testing**: Calculate perplexity using vLLM server with various options
- 🔗 **Concatenation Mode**: Test perplexity on concatenated documents
- 📍 **Document Duplication**: Duplicate first document at start/middle positions
- 📈 **Chunk-based Analysis**: Calculate PPL in chunks for long documents
- 🎯 **Flexible Sampling**: Test specific samples or ranges

## Installation

### Prerequisites

- Python 3.8+
- vLLM server running (see [vLLM documentation](https://docs.vllm.ai/))

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install datasets transformers numpy requests
```

## Quick Start

### 1. Download PG19 Dataset

```bash
python download_pg19.py --output-dir ./pg19_data
```

This will download the PG19 test dataset from HuggingFace and save it to `./pg19_data`.

**Options:**
- `--output-dir`: Output directory (default: `./pg19_data`)
- `--dataset`: HuggingFace dataset name (default: `emozilla/pg19-test`)
- `--split`: Dataset split to download (default: `test`)

### 2. Start vLLM Server

Make sure you have a vLLM server running. For example:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model moonshotai/Kimi-Linear-48B-A3B-Instruct \
    --port 8000
```

### 3. Test Perplexity

```bash
# Basic usage: test first 10 samples
python test_pg19_ppl.py

# Test specific samples
python test_pg19_ppl.py --sample-indices "0,5,10"

# Test a range of samples
python test_pg19_ppl.py --sample-indices "0-5"
```

## Usage

### Basic Perplexity Testing

```bash
# Test first 10 samples (default)
python test_pg19_ppl.py

# Test specific number of samples
python test_pg19_ppl.py --max-samples 20

# Test specific sample indices
python test_pg19_ppl.py --sample-indices "0,5,10,15-20"

# Use custom server URL
python test_pg19_ppl.py --server-url http://localhost:8000

# Specify model ID
python test_pg19_ppl.py --model-id kimi-linear
```

### Concatenation Mode

Test perplexity on concatenated documents:

```bash
# Concatenate all samples
python test_pg19_ppl.py --concatenate --max-samples 5

# Use custom separator
python test_pg19_ppl.py --concatenate --separator "\\n"

# Duplicate first document at the start
python test_pg19_ppl.py --concatenate --duplicate-first-at-start

# Duplicate first document at the middle
python test_pg19_ppl.py --concatenate --duplicate-first-at-middle

# Duplicate at both start and middle
python test_pg19_ppl.py --concatenate --duplicate-first-at-start --duplicate-first-at-middle
```

**Note**: In concatenation mode, the first document is automatically moved to the end. The duplication options add additional copies at the specified positions.

### Advanced Options

```bash
# Limit text length
python test_pg19_ppl.py --max-length 10000

# Custom chunk size for PPL calculation
python test_pg19_ppl.py --chunk-size 1024

# Verbose token-level output
python test_pg19_ppl.py --verbose-tokens

# Custom output file
python test_pg19_ppl.py --output ./my_results.json
```

## Command Line Arguments

### `test_pg19_ppl.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dataset-path` | str | `./pg19_data` | Path to PG19 dataset |
| `--server-url` | str | `http://localhost:8000` | vLLM server URL |
| `--model-id` | str | auto-detect | Model ID or alias (kimi-linear, kimi, qwen3-next, qwen3, qwen) |
| `--max-samples` | int | 10 | Maximum number of samples to test |
| `--sample-indices` | str | None | Comma-separated indices or ranges (e.g., "0,5,10" or "0-5") |
| `--output` | str | `./ppl_results.json` | Output file for results |
| `--max-length` | int | None | Maximum text length in characters |
| `--chunk-size` | int | 2048 | Chunk size in tokens for PPL calculation |
| `--verbose-tokens` | flag | False | Output detailed token-level information |
| `--concatenate` | flag | False | Concatenate all samples into one text |
| `--separator` | str | `\\n\\n` | Separator between samples when concatenating |
| `--duplicate-first-at-start` | flag | False | Duplicate first document at the beginning |
| `--duplicate-first-at-middle` | flag | False | Duplicate first document at the middle position |

### `download_pg19.py`

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--output-dir` | str | `./pg19_data` | Output directory for the dataset |
| `--dataset` | str | `emozilla/pg19-test` | HuggingFace dataset name |
| `--split` | str | `test` | Dataset split to download |

## Output

The script generates a JSON file with the following structure:

```json
{
  "mean_ppl": 15.23,
  "median_ppl": 14.87,
  "std_ppl": 2.45,
  "min_ppl": 12.34,
  "max_ppl": 18.56,
  "num_samples": 10,
  "ppls": [15.23, 14.87, ...]
}
```

## Examples

### Example 1: Basic Testing

```bash
# Download dataset
python download_pg19.py

# Test first 5 samples
python test_pg19_ppl.py --max-samples 5
```

### Example 2: Test Specific Samples

```bash
# Test samples 0, 5, 10, and 15-20
python test_pg19_ppl.py --sample-indices "0,5,10,15-20"
```

### Example 3: Concatenation with Duplication

```bash
# Concatenate 5 samples, duplicate first at start
python test_pg19_ppl.py \
    --concatenate \
    --max-samples 5 \
    --duplicate-first-at-start \
    --separator "\\n\\n"
```

### Example 4: Long Document Analysis

```bash
# Test with custom chunk size for long documents
python test_pg19_ppl.py \
    --concatenate \
    --chunk-size 4096 \
    --max-samples 10
```

## Model Aliases

The script supports the following model aliases:

- `kimi-linear` or `kimi`: `moonshotai/Kimi-Linear-48B-A3B-Instruct`
- `qwen3-next`: `/data/Qwen3-Next-80B-A3B-Instruct`
- `qwen3`: `/data/Qwen3-30B-A3B-Instruct-2507`
- `qwen`: `Qwen/Qwen3-Next-80B-A3B-Instruct`

## Notes

- The script uses vLLM's OpenAI-compatible API to get logprobs
- In concatenation mode, the first document is automatically placed at the end
- Duplication options add additional copies at specified positions
- Chunk-based PPL calculation helps analyze long documents
- The script automatically detects the model from the server if not specified

## Troubleshooting

### Server Connection Error

Make sure your vLLM server is running:

```bash
# Check if server is accessible
curl http://localhost:8000/v1/models
```

### Dataset Not Found

Download the dataset first:

```bash
python download_pg19.py --output-dir ./pg19_data
```

### Tokenizer Loading Error

The script will fall back to character-based estimation if the tokenizer cannot be loaded. This is usually fine for length estimation, but PPL calculation requires proper tokenization.

## License

This tool is provided as-is for research purposes.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

