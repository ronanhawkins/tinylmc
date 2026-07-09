#include "ffn.h"

//feed forward layer structure
void ffn_forward(int layer, TransformerActivations *acts, const TransformerWeights *w){
    mat_mul(acts->ffn_h[layer], acts->ln2_out[layer], w->ffn_W1[layer]);
    mat_add_row_bias(acts->ffn_h[layer], w->ffn_b1[layer]);
    mat_relu(acts->ffn_h[layer]);
    mat_mul(acts->ffn_out[layer], acts->ffn_h[layer], w->ffn_W2[layer]);
    mat_add_row_bias(acts->ffn_out[layer], w->ffn_b2[layer]);
}