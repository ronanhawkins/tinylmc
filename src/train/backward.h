#ifndef BACKWARD_H
#define BACKWARD_H
#include "../math/matrix.h"
#include "../model/model.h"

void unembed_backward(TransformerGrads *g, Matrix *d_final_ln, const Matrix *grad_logits, const TransformerActivations *acts, const TransformerWeights *w);

void ffn_backward(int layer, Matrix *d_ln2_out, Matrix *d_h, const Matrix *d_out, const TransformerActivations *acts, const TransformerWeights *w, TransformerGrads *g);

#endif