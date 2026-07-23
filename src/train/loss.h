#ifndef LOSS_H
#define LOSS_H

#include "../math/matrix.h"

//cross-entropy loss over T positions, fills out_grad_logits with the gradient.
void cross_entropy_loss(float *out_loss, Matrix *out_grad_logits, const Matrix *logits, const int *targets, int T, float grad_scale);

#endif
