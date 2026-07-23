#include "model.h"
#include "../../config.h"
#include "../utils/random.h"
#include "../utils/memory.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_in_parallel() 0
#endif
#include "attention.h"
#include "ffn.h"
#include "layernorm.h"

//initialize model config parameter
TransformerConfig model_config_default(void){
    TransformerConfig cfg;

    cfg.vocab_size = VOCAB_MAX;
    cfg.d_model    = D_MODEL;
    cfg.d_ff       = D_FF;
    cfg.n_heads    = N_HEADS;
    cfg.d_head     = D_HEAD;
    cfg.n_layers   = N_LAYERS;
    cfg.seq_len    = SEQ_LEN;

    return cfg;
}

//alloc weights or gradients struct
TransformerWeights *model_alloc(const TransformerConfig *cfg){
    TransformerWeights *w = safe_malloc(sizeof(TransformerWeights));

    // Input embeddings
    w->token_embed = mat_alloc(cfg->vocab_size, cfg->d_model);
    w->pos_embed = mat_alloc(cfg->seq_len, cfg->d_model);

    // per layer attention weights
    w->attn_Wq = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->attn_Wk = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->attn_Wv = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->attn_Wo = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->attn_ln_gamma = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    w->attn_ln_beta = safe_malloc((size_t)cfg->n_layers * sizeof(float *));

    //allocate memory for each inner weight matrix per layer
    for (int l = 0; l < cfg->n_layers; l++) {
        w->attn_Wq[l] = mat_alloc(cfg->d_model, cfg->d_model);
        w->attn_Wk[l] = mat_alloc(cfg->d_model, cfg->d_model);
        w->attn_Wv[l] = mat_alloc(cfg->d_model, cfg->d_model);
        w->attn_Wo[l] = mat_alloc(cfg->d_model, cfg->d_model);
        w->attn_ln_gamma[l] = safe_malloc((size_t)cfg->d_model * sizeof(float));
        w->attn_ln_beta[l] = safe_malloc((size_t)cfg->d_model * sizeof(float));
    }

    // per layer ffn weights
    w->ffn_W1 = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->ffn_b1 = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    w->ffn_W2 = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    w->ffn_b2 = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    w->ffn_ln_gamma = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    w->ffn_ln_beta  = safe_malloc((size_t)cfg->n_layers * sizeof(float *));

    //allocate memory for each inner weight matrix per layer
    for (int l = 0; l < cfg->n_layers; l++) {
        w->ffn_W1[l] = mat_alloc(cfg->d_model, cfg->d_ff);
        w->ffn_b1[l] = safe_malloc((size_t)cfg->d_ff * sizeof(float));
        w->ffn_W2[l] = mat_alloc(cfg->d_ff, cfg->d_model);
        w->ffn_b2[l] = safe_malloc((size_t)cfg->d_model * sizeof(float));
        w->ffn_ln_gamma[l] = safe_malloc((size_t)cfg->d_model * sizeof(float));
        w->ffn_ln_beta[l]  = safe_malloc((size_t)cfg->d_model * sizeof(float));
    }

    //final layer norm
    w->final_ln_gamma = safe_malloc((size_t)cfg->d_model * sizeof(float));
    w->final_ln_beta  = safe_malloc((size_t)cfg->d_model * sizeof(float));

    //output projection
    w->unembed = mat_alloc(cfg->d_model, cfg->vocab_size);
    
    return w;
}

//alloc activations struct (forward-pass cache, sized for the max sequence length)
TransformerActivations *model_acts_alloc(const TransformerConfig *cfg){
    TransformerActivations *a = safe_malloc(sizeof(TransformerActivations));

    // per layer post-attn-layernorm output + cached mean/rstd
    a->ln1_out  = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->ln1_mean = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    a->ln1_rstd = safe_malloc((size_t)cfg->n_layers * sizeof(float *));

    // per layer Q, K, V projections
    a->attn_Q = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->attn_K = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->attn_V = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));

    // per layer attention scores/weights, stacked across all heads
    // shape [n_heads * seq_len x seq_len], head h occupies rows [h*seq_len .. (h+1)*seq_len)
    a->attn_scores  = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->attn_weights = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));

    // per layer attention output, and residual stream after attention
    a->attn_out = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->resid1   = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));

    // per layer post-ffn-layernorm output + cached mean/rstd
    a->ln2_out  = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->ln2_mean = safe_malloc((size_t)cfg->n_layers * sizeof(float *));
    a->ln2_rstd = safe_malloc((size_t)cfg->n_layers * sizeof(float *));

    // per layer ffn hidden + output, and residual stream after ffn
    a->ffn_h    = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->ffn_out  = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));
    a->resid2   = safe_malloc((size_t)cfg->n_layers * sizeof(Matrix *));

    //allocate memory for each inner activation matrix/buffer per layer
    for (int l = 0; l < cfg->n_layers; l++) {
        a->ln1_out[l]  = mat_alloc(cfg->seq_len, cfg->d_model);
        a->ln1_mean[l] = safe_malloc((size_t)cfg->seq_len * sizeof(float));
        a->ln1_rstd[l] = safe_malloc((size_t)cfg->seq_len * sizeof(float));

        a->attn_Q[l] = mat_alloc(cfg->seq_len, cfg->d_model);
        a->attn_K[l] = mat_alloc(cfg->seq_len, cfg->d_model);
        a->attn_V[l] = mat_alloc(cfg->seq_len, cfg->d_model);

        a->attn_scores[l]  = mat_alloc(cfg->n_heads * cfg->seq_len, cfg->seq_len);
        a->attn_weights[l] = mat_alloc(cfg->n_heads * cfg->seq_len, cfg->seq_len);

        a->attn_out[l] = mat_alloc(cfg->seq_len, cfg->d_model);
        a->resid1[l]   = mat_alloc(cfg->seq_len, cfg->d_model);

        a->ln2_out[l]  = mat_alloc(cfg->seq_len, cfg->d_model);
        a->ln2_mean[l] = safe_malloc((size_t)cfg->seq_len * sizeof(float));
        a->ln2_rstd[l] = safe_malloc((size_t)cfg->seq_len * sizeof(float));

        a->ffn_h[l]   = mat_alloc(cfg->seq_len, cfg->d_ff);
        a->ffn_out[l] = mat_alloc(cfg->seq_len, cfg->d_model);
        a->resid2[l]  = mat_alloc(cfg->seq_len, cfg->d_model);
    }

    //final layer norm output + cached mean/rstd
    a->final_ln_out  = mat_alloc(cfg->seq_len, cfg->d_model);
    a->final_ln_mean = safe_malloc((size_t)cfg->seq_len * sizeof(float));
    a->final_ln_rstd = safe_malloc((size_t)cfg->seq_len * sizeof(float));

    //logits
    a->logits = mat_alloc(cfg->seq_len, cfg->vocab_size);

    return a;
}

//alloc forward-pass scratch workspace (allocated once, reused across every forward call)
ForwardScratch *scratch_alloc(const TransformerConfig *cfg){
    ForwardScratch *s = safe_malloc(sizeof(ForwardScratch));

    //embedding output from input tokens
    s->embed_out = mat_alloc(cfg->seq_len, cfg->d_model);

    //per head temporary working storage
    s->attn_Qh      = mat_alloc(cfg->seq_len, cfg->d_head);
    s->attn_Kh      = mat_alloc(cfg->seq_len, cfg->d_head);
    s->attn_Vh      = mat_alloc(cfg->seq_len, cfg->d_head);
    s->attn_scores  = mat_alloc(cfg->seq_len, cfg->seq_len);
    s->attn_headout = mat_alloc(cfg->seq_len, cfg->d_head);
    s->attn_concat  = mat_alloc(cfg->seq_len, cfg->d_model);

    return s;
}

// xavier init function
static void mat_xavier_init(Matrix *m) {
    float std = sqrtf(2.0f / ((float)m->rows + (float)m->cols));
    size_t n = (size_t)m->rows * (size_t)m->cols;
    for (size_t i = 0; i < n; i++){
        m->data[i] = rng_normal(0.0f, std);
    }
}

// initialization of model weights
// gamma = 1.0, beta = 0.0
// embed = rng_normal(mean=0,stddev=0.02)
// everything else uses xavier initialization
void model_init_weights(TransformerWeights *w, const TransformerConfig *cfg) {
    for (int l = 0; l < cfg->n_layers; l++) {
        mat_xavier_init(w->attn_Wq[l]);
        mat_xavier_init(w->attn_Wk[l]);
        mat_xavier_init(w->attn_Wv[l]);
        mat_xavier_init(w->attn_Wo[l]);
        
        mat_xavier_init(w->ffn_W1[l]);
        mat_xavier_init(w->ffn_W2[l]);

        for(int d = 0; d < cfg->d_model; d++) {
            w->attn_ln_gamma[l][d] = 1.0f;
            w->attn_ln_beta[l][d] = 0.0f;

            w->ffn_ln_gamma[l][d] = 1.0f;
            w->ffn_ln_beta[l][d] = 0.0f;
            w->ffn_b2[l][d] = 0.0f;
        }
        
        for(int d = 0; d < cfg->d_ff; d++) {
            w->ffn_b1[l][d] = 0.0f;
        }
    }

    for (size_t i = 0; i < (size_t)cfg->vocab_size * cfg->d_model; i++) {
        w->token_embed->data[i] = rng_normal(0.0f, 0.02f);
    }

    for (size_t i = 0; i < (size_t)cfg->seq_len * cfg->d_model; i++) {
        w->pos_embed->data[i] = rng_normal(0.0f, 0.02f);
    }

    for (int i = 0; i < cfg->d_model; i++) {
        w->final_ln_gamma[i] = 1.0f;
        w->final_ln_beta[i] = 0.0f;
    }
    
    mat_xavier_init(w->unembed);
}

//initialize model gradients to zero
void model_grads_zero(TransformerGrads *g, const TransformerConfig *cfg) {
    for (int l = 0; l < cfg->n_layers; l++) {
        for (size_t i = 0; i < (size_t)cfg->d_model * cfg->d_model; i++){
            g->attn_Wq[l]->data[i] = 0.0f;
            g->attn_Wk[l]->data[i] = 0.0f;
            g->attn_Wv[l]->data[i] = 0.0f;
            g->attn_Wo[l]->data[i] = 0.0f;
        }
        for (size_t i = 0; i < (size_t)cfg->d_ff * cfg->d_model; i++) {
            g->ffn_W1[l]->data[i] = 0.0f;
            g->ffn_W2[l]->data[i] = 0.0f;
        }
        
        for(int d = 0; d < cfg->d_model; d++) {
            g->attn_ln_gamma[l][d] = 0.0f;
            g->attn_ln_beta[l][d] = 0.0f;

            g->ffn_ln_gamma[l][d] = 0.0f;
            g->ffn_ln_beta[l][d] = 0.0f;
            g->ffn_b2[l][d] = 0.0f;
        }
        
        for(int d = 0; d < cfg->d_ff; d++) {
            g->ffn_b1[l][d] = 0.0f;
        }
    }

    for (size_t i = 0; i < (size_t)cfg->vocab_size * cfg->d_model; i++) {
        g->token_embed->data[i] = 0.0f;
    }

    for (size_t i = 0; i < (size_t)cfg->seq_len * cfg->d_model; i++) {
        g->pos_embed->data[i] = 0.0f;
    }

    for (int i = 0; i < cfg->d_model; i++) {
        g->final_ln_gamma[i] = 0.0f;
        g->final_ln_beta[i] = 0.0f;
    }

    for (size_t i = 0; i < (size_t)cfg->vocab_size * cfg->d_model; i++) {
        g->unembed->data[i] = 0.0f;
    }
}

//accumulate src gradients onto dst (dst += src), elementwise over every tensor.
//same walk as model_grads_zero; used to fold per-thread partial grads together
void model_grads_add_inplace(TransformerGrads *dst, const TransformerGrads *src, const TransformerConfig *cfg) {
    for (int l = 0; l < cfg->n_layers; l++) {
        for (size_t i = 0; i < (size_t)cfg->d_model * cfg->d_model; i++){
            dst->attn_Wq[l]->data[i] += src->attn_Wq[l]->data[i];
            dst->attn_Wk[l]->data[i] += src->attn_Wk[l]->data[i];
            dst->attn_Wv[l]->data[i] += src->attn_Wv[l]->data[i];
            dst->attn_Wo[l]->data[i] += src->attn_Wo[l]->data[i];
        }
        for (size_t i = 0; i < (size_t)cfg->d_ff * cfg->d_model; i++) {
            dst->ffn_W1[l]->data[i] += src->ffn_W1[l]->data[i];
            dst->ffn_W2[l]->data[i] += src->ffn_W2[l]->data[i];
        }

        for(int d = 0; d < cfg->d_model; d++) {
            dst->attn_ln_gamma[l][d] += src->attn_ln_gamma[l][d];
            dst->attn_ln_beta[l][d]  += src->attn_ln_beta[l][d];

            dst->ffn_ln_gamma[l][d] += src->ffn_ln_gamma[l][d];
            dst->ffn_ln_beta[l][d]  += src->ffn_ln_beta[l][d];
            dst->ffn_b2[l][d]       += src->ffn_b2[l][d];
        }

        for(int d = 0; d < cfg->d_ff; d++) {
            dst->ffn_b1[l][d] += src->ffn_b1[l][d];
        }
    }

    //the two vocab-sized tables dominate the walk: let them parallelize
    size_t vtbl = (size_t)cfg->vocab_size * cfg->d_model;
    #pragma omp parallel for if(!omp_in_parallel() && (long)vtbl >= OMP_ELEMENT_MIN_WORK)
    for (size_t i = 0; i < vtbl; i++) {
        dst->token_embed->data[i] += src->token_embed->data[i];
    }

    for (size_t i = 0; i < (size_t)cfg->seq_len * cfg->d_model; i++) {
        dst->pos_embed->data[i] += src->pos_embed->data[i];
    }

    for (int i = 0; i < cfg->d_model; i++) {
        dst->final_ln_gamma[i] += src->final_ln_gamma[i];
        dst->final_ln_beta[i]  += src->final_ln_beta[i];
    }

    #pragma omp parallel for if(!omp_in_parallel() && (long)vtbl >= OMP_ELEMENT_MIN_WORK)
    for (size_t i = 0; i < vtbl; i++) {
        dst->unembed->data[i] += src->unembed->data[i];
    }
}

//save model to file
void model_save(const TransformerWeights *w, const TransformerConfig *cfg, const char *path) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        perror("fopen");
        exit(1);
    }

    // model ID
    fwrite(MODEL_ID, 1, 7, f);

    // config header
    fwrite(cfg, sizeof(TransformerConfig), 1, f);

    // embeddings
    fwrite(w->token_embed->data, sizeof(float), (size_t)cfg->vocab_size * cfg->d_model, f);
    fwrite(w->pos_embed->data,   sizeof(float), (size_t)cfg->seq_len   * cfg->d_model, f);

    // per-layer weights
    for (int l = 0; l < cfg->n_layers; l++) {
        fwrite(w->attn_Wq[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fwrite(w->attn_Wk[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fwrite(w->attn_Wv[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fwrite(w->attn_Wo[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);

        fwrite(w->attn_ln_gamma[l], sizeof(float), (size_t)cfg->d_model, f);
        fwrite(w->attn_ln_beta[l],  sizeof(float), (size_t)cfg->d_model, f);

        fwrite(w->ffn_W1[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_ff, f);
        fwrite(w->ffn_b1[l],       sizeof(float), (size_t)cfg->d_ff, f);

        fwrite(w->ffn_W2[l]->data, sizeof(float), (size_t)cfg->d_ff * cfg->d_model, f);
        fwrite(w->ffn_b2[l],       sizeof(float), (size_t)cfg->d_model, f);

        fwrite(w->ffn_ln_gamma[l], sizeof(float), (size_t)cfg->d_model, f);
        fwrite(w->ffn_ln_beta[l],  sizeof(float), (size_t)cfg->d_model, f);
    }

    // final layer norm
    fwrite(w->final_ln_gamma, sizeof(float), (size_t)cfg->d_model, f);
    fwrite(w->final_ln_beta,  sizeof(float), (size_t)cfg->d_model, f);

    // output projection
    fwrite(w->unembed->data, sizeof(float), (size_t)cfg->d_model * cfg->vocab_size, f);

    fclose(f);
}

//fread wrapper, exits on short read (truncated/corrupt model file)
static void fread_checked(void *ptr, size_t size, size_t count, FILE *f) {
    if (fread(ptr, size, count, f) != count) {
        fprintf(stderr, "model_load: short read (truncated file?)\n");
        exit(1);
    }
}

//load model from file
TransformerWeights *model_load(const char *path, const TransformerConfig *cfg) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        perror("fopen");
        return NULL;
    }

    // check model ID
    char id[7];
    fread_checked(id, 1, 7, f);
    if (memcmp(id, MODEL_ID, 7) != 0) {
        fprintf(stderr, "model_load: bad model ID in %s\n", path);
        fclose(f);
        exit(1);
    }

    // check config matches what caller expects
    TransformerConfig saved_cfg;
    fread_checked(&saved_cfg, sizeof(TransformerConfig), 1, f);
    if (memcmp(&saved_cfg, cfg, sizeof(TransformerConfig)) != 0) {
        fprintf(stderr, "model_load: config mismatch in %s\n", path);
        fclose(f);
        exit(1);
    }

    TransformerWeights *w = model_alloc(cfg);

    // embeddings
    fread_checked(w->token_embed->data, sizeof(float), (size_t)cfg->vocab_size * cfg->d_model, f);
    fread_checked(w->pos_embed->data,   sizeof(float), (size_t)cfg->seq_len   * cfg->d_model, f);

    // per-layer weights
    for (int l = 0; l < cfg->n_layers; l++) {
        fread_checked(w->attn_Wq[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fread_checked(w->attn_Wk[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fread_checked(w->attn_Wv[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);
        fread_checked(w->attn_Wo[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_model, f);

        fread_checked(w->attn_ln_gamma[l], sizeof(float), (size_t)cfg->d_model, f);
        fread_checked(w->attn_ln_beta[l],  sizeof(float), (size_t)cfg->d_model, f);

        fread_checked(w->ffn_W1[l]->data, sizeof(float), (size_t)cfg->d_model * cfg->d_ff, f);
        fread_checked(w->ffn_b1[l],       sizeof(float), (size_t)cfg->d_ff, f);

        fread_checked(w->ffn_W2[l]->data, sizeof(float), (size_t)cfg->d_ff * cfg->d_model, f);
        fread_checked(w->ffn_b2[l],       sizeof(float), (size_t)cfg->d_model, f);

        fread_checked(w->ffn_ln_gamma[l], sizeof(float), (size_t)cfg->d_model, f);
        fread_checked(w->ffn_ln_beta[l],  sizeof(float), (size_t)cfg->d_model, f);
    }

    // final layer norm
    fread_checked(w->final_ln_gamma, sizeof(float), (size_t)cfg->d_model, f);
    fread_checked(w->final_ln_beta,  sizeof(float), (size_t)cfg->d_model, f);

    // output projection
    fread_checked(w->unembed->data, sizeof(float), (size_t)cfg->d_model * cfg->vocab_size, f);

    fclose(f);
    return w;
}

//free weights or gradients struct
void model_free(TransformerWeights *w, const TransformerConfig *cfg) {
    for (int l = 0; l < cfg->n_layers; l++) {
        mat_free(w->attn_Wq[l]);
        mat_free(w->attn_Wk[l]);
        mat_free(w->attn_Wv[l]);
        mat_free(w->attn_Wo[l]);
        free(w->attn_ln_gamma[l]);
        free(w->attn_ln_beta[l]);

        mat_free(w->ffn_W1[l]);
        free(w->ffn_b1[l]);
        mat_free(w->ffn_W2[l]);
        free(w->ffn_b2[l]);
        free(w->ffn_ln_gamma[l]);
        free(w->ffn_ln_beta[l]);
    }

    free(w->attn_Wq);
    free(w->attn_Wk);
    free(w->attn_Wv);
    free(w->attn_Wo);
    free(w->attn_ln_gamma);
    free(w->attn_ln_beta);

    free(w->ffn_W1);
    free(w->ffn_b1);
    free(w->ffn_W2);
    free(w->ffn_b2);
    free(w->ffn_ln_gamma);
    free(w->ffn_ln_beta);

    mat_free(w->token_embed);
    mat_free(w->pos_embed);
    free(w->final_ln_gamma);
    free(w->final_ln_beta);
    mat_free(w->unembed);

    free(w);
}

//free activations struct
void model_acts_free(TransformerActivations *a, const TransformerConfig *cfg) {
    for (int l = 0; l < cfg->n_layers; l++) {
        mat_free(a->ln1_out[l]);
        free(a->ln1_mean[l]);
        free(a->ln1_rstd[l]);

        mat_free(a->attn_Q[l]);
        mat_free(a->attn_K[l]);
        mat_free(a->attn_V[l]);

        mat_free(a->attn_scores[l]);
        mat_free(a->attn_weights[l]);

        mat_free(a->attn_out[l]);
        mat_free(a->resid1[l]);

        mat_free(a->ln2_out[l]);
        free(a->ln2_mean[l]);
        free(a->ln2_rstd[l]);

        mat_free(a->ffn_h[l]);
        mat_free(a->ffn_out[l]);
        mat_free(a->resid2[l]);
    }

    free(a->ln1_out);
    free(a->ln1_mean);
    free(a->ln1_rstd);

    free(a->attn_Q);
    free(a->attn_K);
    free(a->attn_V);

    free(a->attn_scores);
    free(a->attn_weights);

    free(a->attn_out);
    free(a->resid1);

    free(a->ln2_out);
    free(a->ln2_mean);
    free(a->ln2_rstd);

    free(a->ffn_h);
    free(a->ffn_out);
    free(a->resid2);

    mat_free(a->final_ln_out);
    free(a->final_ln_mean);
    free(a->final_ln_rstd);

    mat_free(a->logits);

    free(a);
}

//free forward-pass scratch workspace
void scratch_free(ForwardScratch *s) {
    mat_free(s->embed_out);

    mat_free(s->attn_Qh);
    mat_free(s->attn_Kh);
    mat_free(s->attn_Vh);
    mat_free(s->attn_scores);
    mat_free(s->attn_headout);
    mat_free(s->attn_concat);

    free(s);
}

//count trainable parameters in one matrix
static size_t mat_params(const Matrix *m) {
    return (size_t)m->rows * (size_t)m->cols;
}

//count all trainable parameters in the model
size_t model_param_count(const TransformerWeights *w, const TransformerConfig *cfg) {
    size_t total = 0;

    // embeddings
    total += mat_params(w->token_embed);
    total += mat_params(w->pos_embed);

    // per-layer weights
    for (int l = 0; l < cfg->n_layers; l++) {
        total += mat_params(w->attn_Wq[l]);
        total += mat_params(w->attn_Wk[l]);
        total += mat_params(w->attn_Wv[l]);
        total += mat_params(w->attn_Wo[l]);
        //attn_ln_gamma
        total += (size_t)cfg->d_model;
        //attn_ln_beta
        total += (size_t)cfg->d_model;

        total += mat_params(w->ffn_W1[l]);
        // ffn_b1
        total += (size_t)cfg->d_ff;
        total += mat_params(w->ffn_W2[l]);
        // ffn_b2
        total += (size_t)cfg->d_model;
        // ffn_ln_gamma
        total += (size_t)cfg->d_model;
        // ffn_ln_beta
        total += (size_t)cfg->d_model;
    }

    // final layer norm
    // final_ln_gamma
    total += (size_t)cfg->d_model;
    // final_ln_beta
    total += (size_t)cfg->d_model;

    // output projection
    total += mat_params(w->unembed);

    return total;
}

//forward embedding
void embed_forward(Matrix *out, const int *tokens, int T, const TransformerWeights *w){
    int d_model = w->token_embed->cols;
    for (int t = 0; t < T; t++) {
        int tok = tokens[t];
        assert(tok >= 0 && tok < w->token_embed->rows);
        for (int d = 0; d < d_model; d++) {
            out->data[t * d_model + d] = w->token_embed->data[tok * d_model + d] + w->pos_embed->data[t * d_model + d];
        }
    }
}

//full forward pass
void model_forward(TransformerActivations *acts, const int *tokens, int T, const TransformerWeights *w, const TransformerConfig *cfg, ForwardScratch *scratch){

    //activations and scratch are sized for the full sequence length; a forward runs on
    //the top T rows (generation grows the context one token at a time)
    assert(T >= 1 && T <= cfg->seq_len);

    //embedding output from input tokens
    Matrix *x0 = scratch->embed_out;
    embed_forward(x0, tokens, T, w);

    //x points at the current residual output of different sublayers, starts at embeddings (x0) then resid1, etc.
    Matrix *x = x0;

    for (int l = 0; l < cfg->n_layers; l++) {
        //attention sublayer
        //normalize -> ln1_out[l]
        layernorm_forward(l, LN_ATT, x, T, acts, w);
        //attend -> attn_out[l]
        attention_forward(l, T, acts, w, cfg, scratch);
        //residual: x + attn_out (first T rows)
        Matrix r1 = mat_top(acts->resid1[l], T);
        Matrix xv = mat_top(x, T);
        Matrix av = mat_top(acts->attn_out[l], T);
        mat_add(&r1, &xv, &av);
        //stream moves forward
        x = acts->resid1[l];

        //ffn sublayer
        //normalize -> ln2_out[l]
        layernorm_forward(l, LN_FFN, x, T, acts, w);
        //transform -> ffn_out[l]
        ffn_forward(l, T, acts, w);
        //residual: x + ffn_out (first T rows)
        Matrix r2 = mat_top(acts->resid2[l], T);
        Matrix xv2 = mat_top(x, T);
        Matrix fv  = mat_top(acts->ffn_out[l], T);
        mat_add(&r2, &xv2, &fv);
        //stream moves forward
        x = acts->resid2[l];
    }

    //final layernorm then project to vocabulary logits
    layernorm_forward(0, LN_FINAL, x, T, acts, w);
    //[T x d_model] @ [d_model x vocab] -> logits (first T rows)
    Matrix logv = mat_top(acts->logits, T);
    Matrix lnf  = mat_top(acts->final_ln_out, T);
    mat_mul(&logv, &lnf, w->unembed);
}