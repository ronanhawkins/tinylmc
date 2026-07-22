#ifndef FFN_H
#define FFN_H

#include "model.h"

void ffn_forward(int layer, int T, TransformerActivations *acts, const TransformerWeights *w);

#endif