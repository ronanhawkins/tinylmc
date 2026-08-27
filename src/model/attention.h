#ifndef ATTENTION_H
#define ATTENTION_H

#include "model.h"

void attention_forward(int layer, int t0, int T, TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg, ForwardScratch *scratch);

#endif