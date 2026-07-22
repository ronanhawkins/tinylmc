#ifndef GENERATE_H
#define GENERATE_H

#include "../model/model.h"
#include "../data/tokenizer.h"

//sampling: return a token id from a logits/probs array over the vocab.
//temperature and topk mutate the logits array in place.
int sample_greedy(const float *probs, int vocab_size);
int sample_temperature(float *logits, int vocab_size, float temp);
int sample_topk(float *logits, int vocab_size, int k, float temp);

//autoregressive generation from a prompt; prints prompt + generated tokens
void generate(const TransformerWeights *w, const Vocab *v, const TransformerConfig *cfg, const int *prompt_tokens, int prompt_len, int max_new_tokens, float temperature, int top_k);
void generate_mode(int argc, char **argv);
#endif