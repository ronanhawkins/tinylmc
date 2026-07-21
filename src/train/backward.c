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