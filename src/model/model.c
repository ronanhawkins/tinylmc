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

//alloc weights or gradients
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
    w->attn_ln_beta = safe_malloc((size_t)cfg->n_layers * sizeof(float));
    w->attn_ln_gamma = safe_malloc((size_t)cfg->n_layers * sizeof(float));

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