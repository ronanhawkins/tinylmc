#include "backward.h"

//backwards pass for unembeddings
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

//layernorm backwards
//dispatch layernorm backward to the right cached buffers by type/layer.
//x is the layernorm's input (the residual stream), passed in by model_backward.
//dx (grad into that input) is written, dgamma/dbeta accumulate onto g.
void layernorm_backward(int layer, LNType type, Matrix *dx, const Matrix *dout, const Matrix *x, const TransformerActivations *acts, TransformerGrads *g, const TransformerWeights *w){
    const float *mean, *rstd, *gamma;
    float *dgamma, *dbeta;

    switch (type){
        case LN_ATT:
            mean = acts->ln1_mean[layer];  rstd = acts->ln1_rstd[layer];
            gamma  = w->attn_ln_gamma[layer];
            dgamma = g->attn_ln_gamma[layer]; dbeta = g->attn_ln_beta[layer];
            break;
        case LN_FFN:
            mean = acts->ln2_mean[layer];  rstd = acts->ln2_rstd[layer];
            gamma  = w->ffn_ln_gamma[layer];
            dgamma = g->ffn_ln_gamma[layer];  dbeta = g->ffn_ln_beta[layer];
            break;
        case LN_FINAL:
            mean = acts->final_ln_mean;    rstd = acts->final_ln_rstd;
            gamma  = w->final_ln_gamma;
            dgamma = g->final_ln_gamma;       dbeta = g->final_ln_beta;
            break;
        default:
            fprintf(stderr, "layernorm_backward: bad LNType %d\n", type);
            exit(1);
    }

    mat_layernorm_backward(dx, dgamma, dbeta, dout, x, mean, rstd, gamma);
}

//embed backwards
//backward for out[t] = token_embed[tokens[t]] + pos_embed[t]
//scatter-adds each position's grad into the two embedding tables.
//token_embed uses += because the same token id can occur at multiple positions.
void embed_backward(TransformerGrads *g, const Matrix *d_embed, const int *tokens, int T){
    int d_model = d_embed->cols;
    for (int t = 0; t < T; t++){
        const float *drow = d_embed->data + t * d_model;
        float *tok_row = g->token_embed->data + tokens[t] * d_model;   //row for this token id
        float *pos_row = g->pos_embed->data   + t * d_model;           //row for this position
        for (int e = 0; e < d_model; e++){
            tok_row[e] += drow[e];
            pos_row[e] += drow[e];
        }
    }
}