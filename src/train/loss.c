#include "loss.h"
#include "../../config.h"  // IWYU pragma: keep
#include <math.h>

//softmax for specific row
static void softmax_row(float *row, int n){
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

    //normalize so the row sums to 1
    for (int j = 0; j < n; j++){
        row[j] /= sum;
    }
}

//cross-entropy loss over T positions
//fills out_grad_logits with the gradient of loss with respect to logits
void cross_entropy_loss(float *out_loss, Matrix *out_grad_logits, const Matrix *logits, const int *targets, int T){
    int V = logits->cols;
    float total = 0.0f;
    //each position owns its grad_row
    #pragma omp parallel for reduction(+:total) if((long)T*V >= OMP_ELEMENT_MIN_WORK)
    for (int t = 0; t < T; t++) {
        float *grad_row = out_grad_logits->data + t * V;
        
        //copy this position's logits into grad_row, then softmax in place -> probs
        for (int j = 0; j < V; j++){
            grad_row[j] = logits->data[t * V + j];
        }
        softmax_row(grad_row, V);

        //loss for this position is -log(prob assigned to correct token)
        int tgt = targets[t];
        total += -logf(grad_row[tgt]);

        //gradient is prob - 1
        grad_row[tgt] -= 1.0f;

        //average over T positions
        for (int j = 0; j < V; j++){
            grad_row[j] /= (float)T;
        }
    }
    //mean cross-entropy across positions
    *out_loss = total / (float)T;
}