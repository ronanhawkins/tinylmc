#include "generate.h"
#include "../utils/memory.h"
#include "../utils/random.h"
#include "../quantization/quantize.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

//argmax over an array; works on logits or probs since argmax is scale-monotonic
int sample_greedy(const float *probs, int vocab_size){
    int best = 0;
    float best_val = probs[0];
    for (int i = 1; i < vocab_size; i++){
        if (probs[i] > best_val){ best_val = probs[i]; best = i; }
    }
    return best;
}

//numerically-stable softmax in place (subtract row max before exp)
static void softmax_inplace(float *logits, int vocab_size){
    float max = logits[0];
    for (int i = 1; i < vocab_size; i++) if (logits[i] > max) max = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++){
        logits[i] = expf(logits[i] - max);
        sum += logits[i];
    }
    for (int i = 0; i < vocab_size; i++) logits[i] /= sum;
}

//draw a token from a probability distribution: uniform in [0,1), walk the cumulative sum
static int sample_from_probs(const float *probs, int vocab_size){
    float r = rng_uniform();
    float cum = 0.0f;
    for (int i = 0; i < vocab_size; i++){
        cum += probs[i];
        if (r < cum) return i;
    }
    //fp-rounding fallout guard
    return vocab_size - 1;
}

//temperature sampling: scale logits by 1/temp, softmax, sample. temp<=0 -> greedy.
int sample_temperature(float *logits, int vocab_size, float temp){
    if (temp <= 0.0f) return sample_greedy(logits, vocab_size);
    for (int i = 0; i < vocab_size; i++) logits[i] /= temp;
    softmax_inplace(logits, vocab_size);
    return sample_from_probs(logits, vocab_size);
}

//descending float compare for qsort
static int cmp_float_desc(const void *a, const void *b){
    float fa = *(const float *)a, fb = *(const float *)b;
    if (fa < fb) return 1;
    if (fa > fb) return -1;
    return 0;
}

//top-k sampling: keep the k largest logits, mask the rest to -inf, then temperature-sample.
//k out of range degrades to plain temperature sampling.
int sample_topk(float *logits, int vocab_size, int k, float temp){
    if (k <= 0 || k >= vocab_size) return sample_temperature(logits, vocab_size, temp);
    //greedy is the top-1, always in top-k
    if (temp <= 0.0f) return sample_greedy(logits, vocab_size);

    //find the k-th largest logit as a threshold
    float *sorted = safe_malloc((size_t)vocab_size * sizeof(float));
    memcpy(sorted, logits, (size_t)vocab_size * sizeof(float));
    qsort(sorted, (size_t)vocab_size, sizeof(float), cmp_float_desc);
    float threshold = sorted[k - 1];
    free(sorted);

    //mask everything below the threshold; ties at the threshold are kept
    for (int i = 0; i < vocab_size; i++){
        if (logits[i] < threshold) logits[i] = -INFINITY;
    }
    //-inf entries softmax to 0
    return sample_temperature(logits, vocab_size, temp);
}

//autoregressive generation, seed with the prompt, then sample one token at a time.
//prints the prompt followed by the generated tokens.
void generate(const TransformerWeights *w, const Vocab *v, const TransformerConfig *cfg, const int *prompt_tokens, int prompt_len, int max_new_tokens, float temperature, int top_k){
    if (prompt_len < 1){
        fprintf(stderr, "generate: need at least one prompt token\n");
        return;
    }

    //full history buffer: last seq_len tokens are fed each step (sliding window)
    int cap = prompt_len + max_new_tokens;
    int *history = safe_malloc((size_t)cap * sizeof(int));
    memcpy(history, prompt_tokens, (size_t)prompt_len * sizeof(int));
    int len = prompt_len;

    //own workspace, sized to the max sequence length
    TransformerActivations *acts = model_acts_alloc(cfg);
    ForwardScratch *fs = scratch_alloc(cfg);

    //echo the prompt
    for (int t = 0; t < prompt_len; t++) printf("%s ", v->idx_to_word[prompt_tokens[t]]);
    fflush(stdout);

    //kv cache
    const int *prev_window = NULL;
    int prev_T = 0;

    for (int i = 0; i < max_new_tokens; i++){
        //condition on the last T tokens (T grows until it caps at seq_len)
        int T = (len < cfg->seq_len) ? len : cfg->seq_len;
        const int *window = history + (len - T);

        //an unmoved window start means the cached rows still line up
        int t0 = (window == prev_window) ? prev_T : 0;
        //last_only: only row T-1 of the logits is sampled from, so skip projecting the rest
        model_forward(acts, window, t0, T, w, cfg, fs, 1);
        prev_window = window;
        prev_T = T;

        //only the last position predicts the next token
        float *logits = acts->logits->data + (size_t)(T - 1) * cfg->vocab_size;
        int next = sample_topk(logits, cfg->vocab_size, top_k, temperature);

        printf("%s ", v->idx_to_word[next]);
        fflush(stdout);

        history[len++] = next;
    }
    printf("\n");

    scratch_free(fs);
    model_acts_free(acts, cfg);
    free(history);
}

//file exists checkl
static int gen_file_exists(const char *path){
    FILE *f = fopen(path, "rb");
    if (f){ fclose(f); return 1; }
    return 0;
}

//generate mode entry, load vocab + checkpoint, tokenize the prompt, sample.
void generate_mode(int argc, char **argv){
    //defaults
    const char *ckpt_path  = "model.bin";
    const char *vocab_path = "vocab.txt";
    const char *prompt     = NULL;
    int   max_new_tokens   = 100;
    float temperature      = 0.8f;
    int   top_k            = 40;
    //<0 -> seed from time() for run-to-run variety
    int   seed             = -1;

    //parse args (skip argv[0]=prog, argv[1]="generate")
    for (int i = 2; i < argc; i++){
        if      (strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) ckpt_path = argv[++i];
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) vocab_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) max_new_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = atoi(argv[++i]);
        else fprintf(stderr, "generate: ignoring unknown arg '%s'\n", argv[i]);
    }

    if (prompt == NULL){
        fprintf(stderr, "generate: --prompt is required\n");
        return;
    }
    if (!gen_file_exists(vocab_path)){
        fprintf(stderr, "generate: vocab not found: %s\n", vocab_path);
        return;
    }
    if (!gen_file_exists(ckpt_path)){
        fprintf(stderr, "generate: checkpoint not found: %s\n", ckpt_path);
        return;
    }

    //seed the sampler
    rng_seed(seed < 0 ? (unsigned int)time(NULL) : (unsigned int)seed);

    //vocab, then config sized to the real vocab (must match the checkpoint)
    Vocab *vocab = vocab_load(vocab_path);
    TransformerConfig cfg = model_config_default();
    cfg.vocab_size = vocab->vocab_size;

    //weights (model_load rejects a config mismatch, e.g. wrong vocab).
    //a quantized checkpoint is spotted by its magic and dequantised on load.
    TransformerWeights *w = quant_is_quantized(ckpt_path)
                          ? quant_load(ckpt_path, &cfg)
                          : model_load(ckpt_path, &cfg);
    if (w == NULL){
        fprintf(stderr, "generate: failed to load checkpoint %s\n", ckpt_path);
        return;
    }

    //tokenize the prompt string with the vocab
    int *prompt_tokens;
    int  prompt_len;
    tokenize_string(prompt, vocab, &prompt_tokens, &prompt_len);
    if (prompt_len < 1){
        fprintf(stderr, "generate: prompt has no known tokens after tokenizing\n");
        free(prompt_tokens);
        model_free(w, &cfg);
        return;
    }

    generate(w, vocab, &cfg, prompt_tokens, prompt_len, max_new_tokens, temperature, top_k);

    free(prompt_tokens);
    model_free(w, &cfg);
    vocab_free(vocab);
}