#include "loss.h"
#include "../../config.h"  // IWYU pragma: keep
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_in_parallel() 0
#endif

//softmax front half: subtract the row max, exponentiate in place, return the
//sum of the exponentiated values (the normalize pass is left to the caller)
static float softmax_exp_sum(float *row, int n){
    //find row max to stabilize exp
    float max = row[0];
    for (int j = 1; j < n; j++){
        if (row[j] > max) max = row[j];
    }

    //exponentiate shifted values and accumulate the sum
    float sum = 0.0f;
    for (int j = 0; j < n; j++){
        row[j] = expf(row[j] - max);
        sum += row[j];
    }
    return sum;
}

//cross-entropy loss over T positions
//fills out_grad_logits with (softmax - onehot) * grad_scale.
void cross_entropy_loss(float *out_loss, Matrix *out_grad_logits, const Matrix *logits, const int *targets, int T, float grad_scale){
    int V = logits->cols;
    float total = 0.0f;
    //each position owns its grad_row
    #pragma omp parallel for reduction(+:total) if(!omp_in_parallel() && (long)T*V >= OMP_ELEMENT_MIN_WORK)
    for (int t = 0; t < T; t++) {
        float *grad_row = out_grad_logits->data + t * V;

        //copy this position's logits into grad_row, then exp in place
        for (int j = 0; j < V; j++){
            grad_row[j] = logits->data[t * V + j];
        }
        float sum = softmax_exp_sum(grad_row, V);

        //loss for this position: -log(p_tgt) = log(sum) - log(e_tgt)
        int tgt = targets[t];
        total += logf(sum) - logf(grad_row[tgt]);

        //fused gradient pass: p_j * grad_scale, with p_j = e_j / sum
        float f = grad_scale / sum;
        for (int j = 0; j < V; j++){
            grad_row[j] *= f;
        }
        grad_row[tgt] -= grad_scale;
    }
    //mean cross-entropy across positions
    *out_loss = total / (float)T;
}
