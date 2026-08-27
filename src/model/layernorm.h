#ifndef LAYERNORM_H
#define LAYERNORM_H
#include "../math/matrix.h"
#include "model.h"

//layernorm enum
typedef enum {
    LN_ATT,
    LN_FFN,
    LN_FINAL
} LNType;

void layernorm_forward(int layer_idx, LNType type, const Matrix *x, int t0, int T, TransformerActivations *acts, const TransformerWeights *w);

#endif