#ifndef OPTIMIZER_H
#define OPTIMIZER_H
#include "../model/model.h"

typedef struct {
    //first and second moment estimates
    //has the same shape as weights
    TransformerWeights *m;
    TransformerWeights *v;
    int t;
} AdamState;


AdamState *adam_init(const TransformerConfig *cfg);
void adam_step(TransformerWeights *w, const TransformerGrads *g, AdamState *s, const TransformerConfig *cfg, float lr);
void adam_free(AdamState *s, const TransformerConfig *cfg);

#endif