#include "ffn.h"

//feed forward layer structure
void ffn_forward(int layer, int T, TransformerActivations *acts, const TransformerWeights *w){
    // hidden [T x d_ff] and output [T x d_model]; buffers stay allocated at seq_len
    Matrix ln2 = mat_top(acts->ln2_out[layer], T);
    Matrix h   = mat_top(acts->ffn_h[layer], T);
    Matrix out = mat_top(acts->ffn_out[layer], T);

    mat_mul(&h, &ln2, w->ffn_W1[layer]);
    mat_add_row_bias(&h, w->ffn_b1[layer]);
    mat_relu(&h);
    mat_mul(&out, &h, w->ffn_W2[layer]);
    mat_add_row_bias(&out, w->ffn_b2[layer]);
}