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
