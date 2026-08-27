#include "ffn.h"

//feed forward layer structure
void ffn_forward(int layer, int t0, int T, TransformerActivations *acts, const TransformerWeights *w){
    // hidden [nq x d_ff] and output [nq x d_model]; buffers stay allocated at seq_len
    int nq = T - t0;
    Matrix ln2 = mat_rows(acts->ln2_out[layer], t0, nq);
    Matrix h   = mat_rows(acts->ffn_h[layer], t0, nq);
    Matrix out = mat_rows(acts->ffn_out[layer], t0, nq);

    mat_mul(&h, &ln2, w->ffn_W1[layer]);
    mat_add_row_bias(&h, w->ffn_b1[layer]);
    mat_relu(&h);
    mat_mul(&out, &h, w->ffn_W2[layer]);
    mat_add_row_bias(&out, w->ffn_b2[layer]);
}
