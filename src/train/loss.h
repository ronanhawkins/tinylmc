#include "../math/matrix.h"
#include <math.h>

void cross_entropy_loss(float *out_loss, Matrix *out_grad_logits, const Matrix *logits, const int *targets, int T);