#ifndef BACKWARD_H
#define BACKWARD_H
#include "../math/matrix.h"
#include "../model/model.h"

void unembed_backward(TransformerGrads *g, Matrix *d_final_ln, const Matrix *grad_logits, const TransformerActivations *acts, const TransformerWeights *w);

#endif