#include "../utils/memory.h"
#include "../utils/random.h"
#include "grad_check.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

//compute fake loss to compare against analytical grads
static double ln_loss(const LNContext *c){
    //computer layernorm for current values of x gamma and beta
    mat_layernorm(c->y, c->x, c->gamma, c->beta, c->mean_buf, c->rstd_buf);
    double L = 0.0;
    //compute weighted sum of layernorm output matrix (weighted by Weights matrix)
    int n = c->y->rows * c->y->cols;
    for (int i = 0; i < n; i++){
        L += (double)c->y->data[i] * (double)c->W->data[i];
    }
    return L;
}

//produces numerical gradientsn (computed by finite differences) and compares them with the analytical gradients (computed from backwards pass)
//returns the max relative error
static double sweep_group(const char *name, float *params, const float *grads, int n, const LNContext *c){
    const float eps = 1e-3f;
    double max_rel = 0.0;

    for (int k = 0; k < n; k++){
        float orig = params[k];

        params[k] = orig + eps;
        double Lp = ln_loss(c);

        params[k] = orig - eps;
        double Lm = ln_loss(c);

        //reset before moving on
        params[k] = orig;

        double numerical  = (Lp - Lm) / (2.0 * (double)eps);
        double analytical = (double)grads[k];

        //ensure denominator is not too close to 0 (prevent 0 division) by ensuring it is above 1e-8
        double denom = fmax(fmax(fabs(numerical), fabs(analytical)), 1e-8);
        double rel = fabs(numerical - analytical) / denom;
        if (rel > max_rel) max_rel = rel;
    }

    printf("  %-7s max relative error: %.3e\n", name, max_rel);
    return max_rel;
}

//gradient check
void gradient_check(void){
    //fixed seed so the check is reproducible
    rng_seed(12345);

    int rows = 4;
    int cols = 8;

    //inputs and the fake upstream gradient, all random for a strong test
    Matrix *x = mat_alloc(rows, cols);
    Matrix *W = mat_alloc(rows, cols);
    for (int i = 0; i < rows * cols; i++){
        x->data[i] = rng_normal(0.0f, 1.0f);
        W->data[i] = rng_normal(0.0f, 1.0f);
    }

    //random gamma/beta, not the 1/0 init values, to exercise the real paths
    float *gamma = safe_malloc((size_t)cols * sizeof(float));
    float *beta  = safe_malloc((size_t)cols * sizeof(float));
    for (int j = 0; j < cols; j++){
        gamma[j] = rng_normal(1.0f, 0.5f);
        beta[j]  = rng_normal(0.0f, 0.5f);
    }

    //forward scratch
    Matrix *y = mat_alloc(rows, cols);
    float *mean_buf = safe_malloc((size_t)rows * sizeof(float));
    float *rstd_buf = safe_malloc((size_t)rows * sizeof(float));

    //analytical gradient outputs (dgamma/dbeta must start at 0, backward accumulates)
    Matrix *dx = mat_alloc(rows, cols);
    float *dgamma = safe_calloc((size_t)cols, sizeof(float));
    float *dbeta  = safe_calloc((size_t)cols, sizeof(float));

    LNContext c = { x, y, W, gamma, beta, mean_buf, rstd_buf };

    //analytical pass first, clean forward pass fills mean_buf, rstd_buf as needed for backwards pass
    mat_layernorm(y, x, gamma, beta, mean_buf, rstd_buf);
    mat_layernorm_backward(dx, dgamma, dbeta, W, x, mean_buf, rstd_buf, gamma);

    //numerical check, one group at a time
    printf("layernorm gradient check (rows=%d cols=%d):\n", rows, cols);
    double e_x = sweep_group("dx", x->data, dx->data, rows * cols, &c);
    double e_g = sweep_group("dgamma", gamma, dgamma, cols, &c);
    double e_b = sweep_group("dbeta", beta, dbeta, cols, &c);

    double worst = fmax(fmax(e_x, e_g), e_b);
    //~1e-4 to 1e-3 is the float32 precision floor and counts as pass
    printf("worst: %.3e  ->  %s\n", worst, worst < 1e-2 ? "PASS" : "CHECK");

    //cleanup
    mat_free(x); mat_free(W); mat_free(y); mat_free(dx);
    free(gamma); free(beta); free(mean_buf); free(rstd_buf);
    free(dgamma); free(dbeta);
}