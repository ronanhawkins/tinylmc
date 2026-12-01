# tinylmc

This is a tiny language model I wrote from scratch in plain C. No PyTorch, no BLAS, no libraries at all apart from the standard library and libm. It's a small GPT-style transformer that I trained on TinyStories, mostly so I could actually understand every piece of how these things work.

Everything's hand-rolled: the word-level tokenizer, the matrix maths, attention, layernorm, the feed-forward layers, the backward pass, the Adam optimizer, sampling, a KV cache for faster generation, and quantization for smaller checkpoints.

## Building it

You just need gcc and make.

```
make release   # optimised build, gives you ./slm
make debug     # debug build with AddressSanitizer, gives you ./slm_debug
make clean
```

## Using it

There are four modes:

```
./slm train      [--data data/files.txt] [--vocab vocab.txt] [--checkpoint model.bin] [--epochs 1] [--overfit]
./slm generate   [--checkpoint model.bin] [--vocab vocab.txt] [--prompt "..."] [--tokens 100] [--temp 0.8] [--top-k 40] [--seed N]
./slm quantize   <in.bin> <out.bin> <bits 2..16>
./slm check
```

- **train** reads a list of text files from `data/files.txt` (one path per line), builds the vocab if it doesn't exist yet, and trains. If the checkpoint already exists it carries on from there. `--overfit` trains on a single batch, which is a handy sanity check that the loss actually goes down.
- **generate** loads a checkpoint and vocab and writes a story from your prompt. It works with both normal and quantized checkpoints, it figures out which one it's got by itself.
- **quantize** squashes a checkpoint down to fewer bits per weight. The weights get unpacked back to fp32 for the matmuls, so it saves disk space rather than making it any faster.
- **check** runs a gradient check, comparing my backward pass against numerical gradients.

There's a trained model in `checkpoints/slm01` if you just want to try it:

```
./slm generate --checkpoint checkpoints/slm01/tiny_stories_model_01.bin \
               --vocab checkpoints/slm01/tiny_stories_model_01_vocab.bin \
               --prompt "once upon a time"
```

You can swap in the int8 one from `checkpoints/slm01/qint8/` too.

## How it's put together

It's a pretty standard small GPT-style setup, just written by hand.

- **Tokenizer:** splits text into words and keeps the most common words (anything that shows up at least twice, up to 4096 including `<UNK>`). Everything else becomes `<UNK>`.
- **Embeddings:** each token gets a learned token embedding plus a learned position embedding.
- **Transformer blocks:** each block does layernorm, then multi-head causal self-attention, then a residual add. After that it does layernorm, a ReLU feed-forward layer and another residual add. So the layernorm comes before each sublayer (pre-LN).
- **Output:** a final layernorm, then a projection out to the vocab to get the logits.
- **Training:** cross-entropy loss, then a backward pass I wrote by hand for every layer, then Adam. The grad check is how I know the backward pass is actually right.
- **Generation:** top-k and temperature sampling. The KV cache keeps the keys and values for tokens it's already seen, so each new token only needs one new row worked out instead of the whole sequence again. That only works until the 64-token context fills up. After that the window slides along and it has to recompute everything.
- **Matrix maths:** a basic row-major matrix type with plain loops for matmul, softmax, layernorm and so on. The activation buffers get allocated once at full context length and reused, instead of being reallocated every step.

## Config

All the hyperparameters live in `config.h`. Right now it's really small: 64-dim embeddings, 4 heads, 2 layers, a 64-token context and a vocab of up to 4096 words. If you change the architecture, old checkpoints won't load anymore (it checks the config when loading), so you'll have to retrain.

## Layout

```
src/
  main.c          picks the mode
  utils/          memory helpers, hashmap, rng
  data/           tokenizer and dataset
  math/           matrix ops
  model/          attention, ffn, layernorm, the model itself
  train/          loss, backward pass, adam, training loop, grad check
  inference/      sampling and generation (with kv cache)
  quantization/   quantizing and loading checkpoints
```

## Data

The training data isn't in the repo since it's way too big. Put your text files wherever you like and list their paths in `data/files.txt`.
