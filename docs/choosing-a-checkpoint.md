# Choosing a checkpoint

Pass a checkpoint **directory** or a Hugging Face **repo ID** to mlxcel.
For example, [mlx-community/Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit)
contains the model configuration, tokenizer and MLX SafeTensors weights.
Check the [supported models](supported-models.md) before choosing an export:
a `.safetensors` extension alone does not establish compatibility.

## Check memory and run a model

Before downloading, compare the size of the weight files on the model page
with your available memory. For example, the [Qwen3 export above](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/main)
has about 320 MiB of weights. For a sharded model, add up all the shards.
Leave room for the KV cache, which grows with context length, and for
temporary buffers.

For a closer estimate, use a local directory or a cached model.
`inspect --json` works offline: it will not fetch a missing repo.
Skip the download line if you already have the model.

```bash
model=mlx-community/Qwen3-0.6B-4bit
mlxcel download "$model"
mlxcel inspect --json -m "$model" --max-tokens 4096
```

Read `fits` rather than the exit status. Compare `total_bytes` with
`budget_bytes`; `weights_bytes` and `kv_bytes_total` show how much comes
from the weights and the cache. If the estimate is too high, try a smaller
checkpoint or estimate a shorter context. A fit at 4,096 tokens is not a
guarantee for a longer conversation. If it fits, try a short prompt.
Qwen3 may use part of the output budget for reasoning before it prints an
answer, so allow more than a few tokens:

```bash
mlxcel run "$model" -p "What is the capital of France?" -n 512
```

## If you only found GGUF

mlxcel cannot read, convert or reassemble GGUF files. Look for the same
model, size and instruction-tuning variant in [mlx-community](https://huggingface.co/mlx-community)
or the publisher's MLX exports. If no export exists, check whether
[MLX-LM](https://github.com/ml-explore/mlx-lm) supports the original text
model. On a machine with MLX-LM installed, convert the **original** weights,
not the GGUF file:

```bash
mlx_lm.convert --hf-path Qwen/Qwen3-0.6B --mlx-path ./qwen3-mlx -q --q-bits 4
mlxcel inspect --json -m ./qwen3-mlx --max-tokens 4096
```

If the original weights are unavailable, choose another checkpoint or use a
runtime that reads GGUF directly.
