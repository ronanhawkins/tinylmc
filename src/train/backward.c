#include "backward.h"

//backwards pass for embeddings
void unembed_backward(TransformerGrads *g, Matrix *d_final_ln, const Matrix *grad_logits, const TransformerActivations *acts, const TransformerWeights *w){
    mat_mul_atb(g->unembed, acts->final_ln_out, grad_logits);
    mat_mul_abt(d_final_ln, grad_logits, w->unembed);
}