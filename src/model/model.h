#ifndef MODEL_H
#define MODEL_H

#include "../math/matrix.h"
#include <stddef.h>

//model configuration struct
typedef struct {
    int vocab_size;
    int d_model;
    int d_ff;
    int n_heads;
    int d_head;
    int n_layers;
    int seq_len;
} TransformerConfig;

//Transformer Weight Struct
typedef struct {
    // Input embeddings
    
    // [vocab_size x d_model]
    // one row per each token
    // each row is the token's learned d_model-dimensional vector
    Matrix *token_embed;
    // [seq_len x d_model]
    // one row for each position in the context
    // used to encode the position of each token in the sequence
    Matrix *pos_embed;

    // Per-layer attention weights (allocate as arrays of length n_layers)
    
    // Wq,Wk,Wv -> [d_model x d_model]
    // project the post-layernorm output into queries, keys, and values
    // for self-attention: Wq -> queries, Wk -> keys, Wv -> values
    Matrix **attn_Wq;
    Matrix **attn_Wk;
    Matrix **attn_Wv;
    // [d_model x d_model]
    // Projects the concatenated multi-head output back into d_model space,
    // mixing information across heads before it re-enters the residual stream
    // output projection
    Matrix **attn_Wo;
    // [n_layers] of [d_model]
    //learned scale (gamma) and shift (beta) for each layernorm before attention
    float  **attn_ln_gamma;
    float  **attn_ln_beta;

    // weights and biases for the FFN sublayer
    // W1 -> [n_layers] of [d_model x d_ff]
    // b1 -> [n_layers] of [d_ff]
    // projects from model width (i.e. 64) to hidden layer width (i.e. 256)
    Matrix **ffn_W1;
    float  **ffn_b1;
    // W2 ->[n_layers] of [d_ff x d_model]
    // b2 -> [n_layers] of [d_model]
    // projects back down from hidden layer width (i.e. 256) to model width (i.e. 64)
    Matrix **ffn_W2;
    float  **ffn_b2;
    // [n_layers] of [d_model]
    // learned scale (gamma) and shift (beta) for each layernorm before ffn
    float  **ffn_ln_gamma;
    float  **ffn_ln_beta;

    // Final layer norm
    // [d_model]
    float *final_ln_gamma;
    float *final_ln_beta;

    // Output projection (unembedding)
    // [d_model x vocab_size]
    Matrix *unembed;
} TransformerWeights;

// Gradients for the transformer weights (same struct, different name for readability)
typedef TransformerWeights TransformerGrads;

// Transformer Activations struct
typedef struct {
    // Per layer
    // output of pre-attention layer norm
    Matrix **ln1_out;
    // mean and stddev of layernorm (cached for backwards pass)
    float  **ln1_mean;
    float  **ln1_rstd;
    //query/key/values produced from ln1_out from attn_Wq, Wk, Wv
    Matrix **attn_Q;
    Matrix **attn_K;
    Matrix **attn_V;
    // scores -> pre-softmax [T x T] per head
    // weights -> post-softmax
    Matrix **attn_scores;
    Matrix **attn_weights;
    //final weighted output of attention
    Matrix **attn_out;
    //after attention residual
    Matrix **resid1;
    //output of pre-ffn layernorm
    Matrix **ln2_out;
    // mean and stddev of layernorm (cached for backwards pass)
    float  **ln2_mean;
    float  **ln2_rstd;
    // FFN hidden layer
    Matrix **ffn_h;
    // Output of FFN
    Matrix **ffn_out;
    // residual stream after FFN
    Matrix **resid2;

    // Final
    // output of final layernorm
    Matrix *final_ln_out;
    // mean and stddev of layernorm (cached for backwards pass)
    float  *final_ln_mean;
    float  *final_ln_rstd;
    //raw per-position scores over the vocabulary
    Matrix *logits;
} TransformerActivations;

// Forward-pass scratch workspace (allocated once, reused across every forward call)
typedef struct {
    //embedding output from input tokens
    Matrix *embed_out;
    //per head temporary working storage
    Matrix *attn_Qh;
    Matrix *attn_Kh;
    Matrix *attn_Vh;
    Matrix *attn_scores;
    Matrix *attn_headout;
    Matrix *attn_concat;
} ForwardScratch;

// row-view over the first `rows` rows: shares data/cols, only .rows differs
static inline Matrix mat_top(const Matrix *m, int rows){
    Matrix v = *m;
    v.rows = rows;
    return v;
}

// row-view over `nrows` rows starting at row `start`: shares cols, data points into the
// middle of the parent. mat_top(m, n) == mat_rows(m, 0, n).
static inline Matrix mat_rows(const Matrix *m, int start, int nrows){
    Matrix v = *m;
    v.data = m->data + (size_t)start * m->cols;
    v.rows = nrows;
    return v;
}

// config
TransformerConfig model_config_default(void);

// allocation
// allocate model weights/gradients
TransformerWeights *model_alloc(const TransformerConfig *cfg);
//allocate transformer activations
TransformerActivations *model_acts_alloc(const TransformerConfig *cfg);
//allocate forward-pass scratch workspace
ForwardScratch *scratch_alloc(const TransformerConfig *cfg);

// initialization
void model_init_weights(TransformerWeights *w, const TransformerConfig *cfg);
void model_grads_zero(TransformerGrads *g, const TransformerConfig *cfg);

// save/load
void model_save(const TransformerWeights *w, const TransformerConfig *cfg, const char *path);
TransformerWeights *model_load(const char *path, const TransformerConfig *cfg);

// free
void model_free(TransformerWeights *w, const TransformerConfig *cfg);
void model_acts_free(TransformerActivations *a, const TransformerConfig *cfg);
void scratch_free(ForwardScratch *s);

// count number of trainable parameters
size_t model_param_count(const TransformerWeights *w, const TransformerConfig *cfg);

void embed_forward(Matrix *out, const int *tokens, int t0, int T, const TransformerWeights *w);
//full forward pass over rows t0..T-1
//last_only=1 computes logits for the final position only (row T-1); rows 0..T-2 of
//acts->logits are left holding whatever was there before. Only generation may use it —
//anything reading the full logits block (loss, backward, grad_check) must pass 0.
void model_forward(TransformerActivations *acts, const int *tokens, int t0, int T, const TransformerWeights *w, const TransformerConfig *cfg, ForwardScratch *scratch, int last_only);

#endif