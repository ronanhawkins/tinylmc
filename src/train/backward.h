#ifndef BACKWARD_H
#define BACKWARD_H
#include "../math/matrix.h"
#include "../model/model.h"
#include <math.h>
#include <stdlib.h>
#include "../utils/memory.h"
#include "../model/layernorm.h"
#include <stdio.h>

typedef struct {
    Matrix *d_concat;    // [T x d_model]  grad into concatenated heads (from Wo)
    Matrix *concat;      // [T x d_model]  reconstructed head outputs (for Wo weight grad)
    Matrix *d_Q, *d_K, *d_V;   // [T x d_model]  full per-projection input grads
    Matrix *d_ln1_tmp;   // [T x d_model]  temp for summing the three ln1_out contributions
    Matrix *Qh, *Kh, *Vh;      // [T x d_head]  per-head gathered slices
    Matrix *dhead;       // [T x d_head]  d_head_out for the current head
    Matrix *headwork;    // [T x d_head]  reused: head_out recon, then d_V/d_Q/d_K
    Matrix *dscore;      // [T x T]       d_weights, overwritten in place to d_scores
} AttnBackwardScratch;

typedef struct {
    Matrix *embed_out;    // recomputed embedding output (layer-0 LN_ATT input)
    Matrix *d_x;          // running residual-stream gradient
    Matrix *d_final_ln;   // grad into final_ln_out (from unembed)
    Matrix *d_ln1_out;    // grad into ln1_out[l] (from attention)
    Matrix *d_ln2_out;    // grad into ln2_out[l] (from ffn)
    Matrix *d_branch;     // through-subblock grad, added onto d_x at each residual
    Matrix *d_h;          // ffn hidden-grad scratch [T x d_ff]
    AttnBackwardScratch *attn;
} BackwardScratch;

void unembed_backward(TransformerGrads *g, Matrix *d_final_ln, const Matrix *grad_logits, const TransformerActivations *acts, const TransformerWeights *w);

void ffn_backward(int layer, Matrix *d_ln2_out, Matrix *d_h, const Matrix *d_out, const TransformerActivations *acts, const TransformerWeights *w, TransformerGrads *g);

AttnBackwardScratch *attn_back_scratch_alloc(const TransformerConfig *cfg);
void attn_back_scratch_free(AttnBackwardScratch *bs);
void attention_backward(int layer, Matrix *d_ln1_out, const Matrix *d_attn_out, const TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg, TransformerGrads *g, AttnBackwardScratch *bs);

void layernorm_backward(int layer, LNType type, Matrix *dx, const Matrix *dout, const Matrix *x, const TransformerActivations *acts, TransformerGrads *g, const TransformerWeights *w);

void embed_backward(TransformerGrads *g, const Matrix *d_embed, const int *tokens, int T);

BackwardScratch *backward_scratch_alloc(const TransformerConfig *cfg);
void backward_scratch_free(BackwardScratch *bs);
void model_backward(TransformerGrads *g, const TransformerActivations *acts, const int *tokens, int T, const TransformerWeights *w, const TransformerConfig *cfg, BackwardScratch *bs, const Matrix *grad_logits);
#endif