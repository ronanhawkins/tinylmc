#include "backward.h"

//backwards pass for embeddings
void unembed_backward(TransformerGrads *g, Matrix *d_final_ln, const Matrix *grad_logits, const TransformerActivations *acts, const TransformerWeights *w){
    mat_mul_atb(g->unembed, acts->final_ln_out, grad_logits);
    mat_mul_abt(d_final_ln, grad_logits, w->unembed);
}

//backwards pass for ffn
void ffn_backward(int layer, Matrix *d_ln2_out, Matrix *d_h, const Matrix *d_out, const TransformerActivations *acts, const TransformerWeights *w, TransformerGrads *g){
    //initialize data
    int T       = d_out->rows;
    int d_model = d_out->cols;
    int d_ff    = acts->ffn_h[layer]->cols;

    //back through second linear
    //ffn_out = h @ W2 + b2
    //W2 grad = h^T @ d_out
    mat_mul_atb(g->ffn_W2[layer], acts->ffn_h[layer], d_out);

    //b2 grad = column-sum of d_out over T rows (bias adds to every row)
    for (int j = 0; j < d_model; j++){
        float sum = 0.0f;
        for (int t = 0; t < T; t++){
            sum += d_out->data[t * d_model + j];
        }
        g->ffn_b2[layer][j] = sum;
    }

    //grad into the post-relu hidden
    //d_h = d_out @ W2^T
    mat_mul_abt(d_h, d_out, w->ffn_W2[layer]);

    //back through relu
    //ffn_h is post-relu, zero exactly where pre-relu was <= 0, so it masks correctly
    //after this, d_h is the grad w.r.t. the pre-relu hidden (the W1+b1 output)
    mat_relu_backward(d_h, acts->ffn_h[layer]);

    //back through first linear 
    //hidden = ln2_out @ W1 + b1
    //W1 grad = ln2_out^T @ d_h
    mat_mul_atb(g->ffn_W1[layer], acts->ln2_out[layer], d_h);

    //b1 grad = column-sum of d_h over the T rows
    for (int j = 0; j < d_ff; j++){
        float sum = 0.0f;
        for (int t = 0; t < T; t++){
            sum += d_h->data[t * d_ff + j];
        }
        g->ffn_b1[layer][j] = sum;
    }

    //grad flowing back to the ffn-layernorm output, consumed next
    //d_ln2_out = d_h @ W1^T
    mat_mul_abt(d_ln2_out, d_h, w->ffn_W1[layer]);
}

// ATTENTION BACKWARDS

//allocate scratch
AttnBackwardScratch *attn_back_scratch_alloc(const TransformerConfig *cfg){
    AttnBackwardScratch *bs = safe_malloc(sizeof(AttnBackwardScratch));
    int T = cfg->seq_len, dm = cfg->d_model, dh = cfg->d_head;
    bs->d_concat  = mat_alloc(T, dm);
    bs->concat    = mat_alloc(T, dm);
    bs->d_Q       = mat_alloc(T, dm);
    bs->d_K       = mat_alloc(T, dm);
    bs->d_V       = mat_alloc(T, dm);
    bs->d_ln1_tmp = mat_alloc(T, dm);
    bs->Qh        = mat_alloc(T, dh);
    bs->Kh        = mat_alloc(T, dh);
    bs->Vh        = mat_alloc(T, dh);
    bs->dhead     = mat_alloc(T, dh);
    bs->headwork  = mat_alloc(T, dh);
    bs->dscore    = mat_alloc(T, T);
    return bs;
}

//free scratch
void attn_back_scratch_free(AttnBackwardScratch *bs){
    mat_free(bs->d_concat); mat_free(bs->concat);
    mat_free(bs->d_Q); mat_free(bs->d_K); mat_free(bs->d_V);
    mat_free(bs->d_ln1_tmp);
    mat_free(bs->Qh); mat_free(bs->Kh); mat_free(bs->Vh);
    mat_free(bs->dhead); mat_free(bs->headwork);
    mat_free(bs->dscore);
    free(bs);
}

//per-head copy helpers

//gather head h's [T x d_head] slice out of a [T x d_model] matrix, contiguous
static void gather_head(Matrix *dst, const Matrix *src, int h, int d_head, int d_model, int T){
    for (int t = 0; t < T; t++)
        for (int e = 0; e < d_head; e++)
            dst->data[t * d_head + e] = src->data[t * d_model + h * d_head + e];
}

//scatter a contiguous [T x d_head] into head h's slice of a [T x d_model] matrix
static void scatter_head(Matrix *dst, const Matrix *src, int h, int d_head, int d_model, int T){
    for (int t = 0; t < T; t++)
        for (int e = 0; e < d_head; e++)
            dst->data[t * d_model + h * d_head + e] = src->data[t * d_head + e];
}

//backward pass function for attention
void attention_backward(int layer, Matrix *d_ln1_out, const Matrix *d_attn_out, const TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg, TransformerGrads *g, AttnBackwardScratch *bs){
    int T       = cfg->seq_len;
    int d_model = cfg->d_model;
    int d_head  = cfg->d_head;
    float inv_sqrt = 1.0f / sqrtf((float)d_head);

    //grad into the concat, through Wo
    //d_concat = d_attn_out @ Wo^T
    mat_mul_abt(bs->d_concat, d_attn_out, w->attn_Wo[layer]);

    //per head: reconstruct concat, then backprop through V, softmax, and Q@K^T
    for (int h = 0; h < cfg->n_heads; h++){
        gather_head(bs->Qh, acts->attn_Q[layer], h, d_head, d_model, T);
        gather_head(bs->Kh, acts->attn_K[layer], h, d_head, d_model, T);
        gather_head(bs->Vh, acts->attn_V[layer], h, d_head, d_model, T);

        //weights_h: head h's block of the post-softmax cache is a contiguous [T x T]
        Matrix weights_h = { acts->attn_weights[layer]->data + (size_t)h * T * T, T, T };

        //reconstruct head_out_h = weights_h @ V_h, scatter into concat (for Wo grad)
        mat_mul(bs->headwork, &weights_h, bs->Vh);
        scatter_head(bs->concat, bs->headwork, h, d_head, d_model, T);

        //grad arriving at this head's output = head h's slice of d_concat
        //d_head_out_h
        gather_head(bs->dhead, bs->d_concat, h, d_head, d_model, T);

        //back through head_out = weights @ V
        //d_weights = d_head_out @ V^T   [T x T]
        mat_mul_abt(bs->dscore, bs->dhead, bs->Vh);
        //d_V_h = weights^T @ d_head_out  [T x d_head]
        mat_mul_atb(bs->headwork, &weights_h, bs->dhead);
        scatter_head(bs->d_V, bs->headwork, h, d_head, d_model, T);

        //back through the row-wise softmax, in place on dscore:
        // s = sum_j d_weights[i][j] * weights[i][j]
        // d_scores[i][j] = weights[i][j] * (d_weights[i][j] - s)
        //masked entries are zeroed out
        for (int i = 0; i < T; i++){
            const float *wrow  = weights_h.data + i * T;
            float *dsrow = bs->dscore->data + i * T;
            // sensitive reduction, accumulate in double
            double s = 0.0;
            for (int j = 0; j < T; j++) s += (double)dsrow[j] * (double)wrow[j];
            for (int j = 0; j < T; j++) dsrow[j] = wrow[j] * (dsrow[j] - (float)s);
        }

        //undo the 1/sqrt(d_head) scale applied to the forward scores
        mat_scale(bs->dscore, inv_sqrt);

        //back through scores = Q @ K^T
        //d_Q_h = d_scores @ K_h    [T x d_head]
        mat_mul(bs->headwork, bs->dscore, bs->Kh);
        scatter_head(bs->d_Q, bs->headwork, h, d_head, d_model, T);
        //d_K_h = d_scores^T @ Q_h  [T x d_head]
        mat_mul_atb(bs->headwork, bs->dscore, bs->Qh);
        scatter_head(bs->d_K, bs->headwork, h, d_head, d_model, T);
    }

    //Wo grad = concat^T @ d_attn_out
    mat_mul_atb(g->attn_Wo[layer], bs->concat, d_attn_out);

    //back through the Q/K/V projections (Q = ln1_out @ Wq, etc.)
    mat_mul_atb(g->attn_Wq[layer], acts->ln1_out[layer], bs->d_Q);
    mat_mul_atb(g->attn_Wk[layer], acts->ln1_out[layer], bs->d_K);
    mat_mul_atb(g->attn_Wv[layer], acts->ln1_out[layer], bs->d_V);

    // input grad: ln1_out fed all three projections, so the three grads SUM
    // Q contribution (assign)
    mat_mul_abt(d_ln1_out,     bs->d_Q, w->attn_Wq[layer]);
    mat_mul_abt(bs->d_ln1_tmp, bs->d_K, w->attn_Wk[layer]);
    // + K contribution
    mat_add_inplace(d_ln1_out, bs->d_ln1_tmp);
    mat_mul_abt(bs->d_ln1_tmp, bs->d_V, w->attn_Wv[layer]);
    // + V contribution
    mat_add_inplace(d_ln1_out, bs->d_ln1_tmp);
}