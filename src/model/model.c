#include "model.h"
#include "../../config.h"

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