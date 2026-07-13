#ifndef LOSS_H
#define LOSS_H

#include "../math/matrix.h"

void cross_entropy_loss(float *out_loss, Matrix *out_grad_logits, const Matrix *logits, const int *targets, int T);

#endif