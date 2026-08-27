#ifndef FFN_H
#define FFN_H

#include "model.h"

void ffn_forward(int layer, int t0, int T, TransformerActivations *acts, const TransformerWeights *w);

#endif