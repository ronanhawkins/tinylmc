#include "../utils/memory.h"
#include "../utils/random.h"
#include "backward.h"
#include "grad_check.h"
#include "../model/ffn.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// SHARED FUNCTIONS

//loss callback, each component defines its own, receiving its own context
typedef double (*loss_fn_t)(const void *ctx);

//numerical grads (finite differences) vs analytical grads (backward pass)
//returns max relative error
static double sweep_group(const char *name, float *params, const float *grads, int n, loss_fn_t loss, const void *ctx){
    const float eps = 1e-2f;
    double max_rel = 0.0;
    for (int k = 0; k < n; k++){
        float orig = params[k];
        params[k] = orig + eps;
        double Lp = loss(ctx);
        params[k] = orig - eps;
        double Lm = loss(ctx);
        //reset before moving on
        params[k] = orig;
        double numerical  = (Lp - Lm) / (2.0 * (double)eps);
        double analytical = (double)grads[k];
        //guard denominator so near-zero grads don't cause division by 0 errors
        double denom = fmax(fmax(fabs(numerical), fabs(analytical)), 1e-8);
        double rel = fabs(numerical - analytical) / denom;
        if (rel > max_rel) max_rel = rel;
    }
    printf("  %-11s max relative error: %.3e\n", name, max_rel);
    return max_rel;
}

// LAYERNORM CHECKS

typedef struct {
    Matrix *x, *y, *W;
    float *gamma, *beta, *mean_buf, *rstd_buf;
} LNContext;

//fake loss L = sum(y .* W), so dL/dy == W
static double ln_loss(const void *ctx){
    const LNContext *c = ctx;
    mat_layernorm(c->y, c->x, c->gamma, c->beta, c->mean_buf, c->rstd_buf);
    double L = 0.0;
    int n = c->y->rows * c->y->cols;
    for (int i = 0; i < n; i++){
        L += (double)c->y->data[i] * (double)c->W->data[i];
    }
    return L;
}

static void check_layernorm(void){
    //self-seeded so this check reproduces independently
    rng_seed(12345);
    int rows = 4, cols = 8;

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
    Matrix *y = mat_alloc(rows, cols);
    float *mean_buf = safe_malloc((size_t)rows * sizeof(float));
    float *rstd_buf = safe_malloc((size_t)rows * sizeof(float));

    //analytical outputs (dgamma/dbeta start at 0, backward accumulates)
    Matrix *dx = mat_alloc(rows, cols);
    float *dgamma = safe_calloc((size_t)cols, sizeof(float));
    float *dbeta  = safe_calloc((size_t)cols, sizeof(float));

    LNContext c = { x, y, W, gamma, beta, mean_buf, rstd_buf };

    //analytical first: clean forward fills mean/rstd for the backward,
    //before the sweep clobbers them through ln_loss
    mat_layernorm(y, x, gamma, beta, mean_buf, rstd_buf);
    mat_layernorm_backward(dx, dgamma, dbeta, W, x, mean_buf, rstd_buf, gamma);

    printf("layernorm gradient check (rows=%d cols=%d):\n", rows, cols);
    double e_x = sweep_group("dx", x->data, dx->data, rows * cols, ln_loss, &c);
    double e_g = sweep_group("dgamma", gamma, dgamma, cols, ln_loss, &c);
    double e_b = sweep_group("dbeta", beta, dbeta, cols, ln_loss, &c);
    double worst = fmax(fmax(e_x, e_g), e_b);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 1e-2 ? "PASS" : "FAIL");

    mat_free(x); mat_free(W); mat_free(y); mat_free(dx);
    free(gamma); free(beta); free(mean_buf); free(rstd_buf);
    free(dgamma); free(dbeta);
}

// UNEMBED CHECK

typedef struct {
    //input
    Matrix *final_ln_out;
    //weight
    Matrix *unembed;
    //forward scratch
    Matrix *logits;
    //fake upstream grad, doubles as grad_logits
    Matrix *W;
} UnembedContext;

//fake loss L = sum(logits .* W), so dL/dlogits == W (the grad_logits seed)
static double unembed_loss(const void *ctx){
    const UnembedContext *c = ctx;
    //logits = final_ln_out @ unembed
    mat_mul(c->logits, c->final_ln_out, c->unembed);
    double L = 0.0;
    int n = c->logits->rows * c->logits->cols;
    for (int i = 0; i < n; i++){
        L += (double)c->logits->data[i] * (double)c->W->data[i];
    }
    return L;
}

static void check_unembed(void){
    rng_seed(6767);
    int T = 4, d_model = 8, vocab = 6;   //small vocab, real vocab=4096 would be very slow

    Matrix *final_ln_out = mat_alloc(T, d_model);
    Matrix *unembed = mat_alloc(d_model, vocab);
    //grad_logits seed
    Matrix *W = mat_alloc(T, vocab);
    for (int i = 0; i < T * d_model; i++) final_ln_out->data[i] = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < d_model * vocab; i++) unembed->data[i] = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < T * vocab; i++) W->data[i] = rng_normal(0.0f, 1.0f);

    //forward scratch
    Matrix *logits = mat_alloc(T, vocab);

    //analytical outputs
    Matrix *g_unembed  = mat_alloc(d_model, vocab);
    Matrix *d_final_ln = mat_alloc(T, d_model);

    //0 all unused fields
    TransformerWeights w = {0}; w.unembed = unembed;
    TransformerActivations acts = {0}; acts.final_ln_out = final_ln_out;
    TransformerGrads g = {0}; g.unembed = g_unembed;

    //analytical, grad_logits seed = W
    unembed_backward(&g, d_final_ln, W, &acts, &w);

    UnembedContext c = { final_ln_out, unembed, logits, W };

    printf("unembed gradient check (T=%d d_model=%d vocab=%d):\n", T, d_model, vocab);
    double e_u = sweep_group("d_unembed", unembed->data, g_unembed->data, d_model * vocab, unembed_loss, &c);
    double e_f = sweep_group("d_final_ln", final_ln_out->data, d_final_ln->data, T * d_model, unembed_loss, &c);
    double worst = fmax(e_u, e_f);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 1e-2 ? "PASS" : "FAIL");

    mat_free(final_ln_out); mat_free(unembed); mat_free(W); mat_free(logits);
    mat_free(g_unembed); mat_free(d_final_ln);
}

// FFN CHECK

typedef struct {
    //holds ln2_out (input), ffn_h, ffn_out
    TransformerActivations *acts;
    //holds W1/b1/W2/b2
    TransformerWeights *w;
    //fake upstream grad on ffn_out, doubles as d_out seed
    Matrix *W;
} FFNContext;

//fake loss L = sum(ffn_out .* W), so dL/dffn_out == W
//recomputes the full FFN
static double ffn_loss(const void *ctx){
    const FFNContext *c = ctx;
    //writes acts->ffn_h[0], acts->ffn_out[0]
    ffn_forward(0, c->acts, c->w);
    const Matrix *out = c->acts->ffn_out[0];
    double L = 0.0;
    int n = out->rows * out->cols;
    for (int i = 0; i < n; i++){
        L += (double)out->data[i] * (double)c->W->data[i];
    }
    return L;
}

static void check_ffn(void){
    rng_seed(170107);
    int T = 4, d_model = 8, d_ff = 16;

    //inputs/weights/seed, all random
    Matrix *ln2_out = mat_alloc(T, d_model);
    Matrix *W1 = mat_alloc(d_model, d_ff);
    Matrix *W2 = mat_alloc(d_ff, d_model);
    float *b1 = safe_malloc((size_t)d_ff * sizeof(float));
    float *b2 = safe_malloc((size_t)d_model * sizeof(float));
    //grad on ffn_out
    Matrix *Wseed = mat_alloc(T, d_model);
    for (int i = 0; i < T * d_model; i++) ln2_out->data[i] = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < d_model * d_ff; i++) W1->data[i] = rng_normal(0.0f, 0.5f);
    for (int i = 0; i < d_ff * d_model; i++) W2->data[i] = rng_normal(0.0f, 0.5f);
    for (int j = 0; j < d_ff; j++) b1[j] = rng_normal(0.0f, 0.5f);
    for (int j = 0; j < d_model; j++) b2[j] = rng_normal(0.0f, 0.5f);
    for (int i = 0; i < T * d_model; i++) Wseed->data[i] = rng_normal(0.0f, 1.0f);

    //forward scratch caches
    Matrix *ffn_h   = mat_alloc(T, d_ff);
    Matrix *ffn_out = mat_alloc(T, d_model);

    //analytical outputs
    Matrix *g_W1 = mat_alloc(d_model, d_ff);
    Matrix *g_W2 = mat_alloc(d_ff, d_model);
    float *g_b1 = safe_malloc((size_t)d_ff * sizeof(float));
    float *g_b2 = safe_malloc((size_t)d_model * sizeof(float));
    Matrix *d_ln2_out = mat_alloc(T, d_model);
    //backward scratch
    Matrix *d_h = mat_alloc(T, d_ff);

    //partial structs. these arrays are Matrix** / float**, so &local gives a
    //1 element array as long as layer index 0 is the only one used.
    TransformerActivations acts = {0};
    acts.ln2_out = &ln2_out; acts.ffn_h = &ffn_h; acts.ffn_out = &ffn_out;
    TransformerWeights w = {0};
    w.ffn_W1 = &W1; w.ffn_W2 = &W2; w.ffn_b1 = &b1; w.ffn_b2 = &b2;
    TransformerGrads g = {0};
    g.ffn_W1 = &g_W1; g.ffn_W2 = &g_W2; g.ffn_b1 = &g_b1; g.ffn_b2 = &g_b2;

    //analytical first, clean forward populates ffn_h (relu mask), then backward,
    //before the sweep clobbers ffn_h through ffn_loss
    ffn_forward(0, &acts, &w);
    ffn_backward(0, d_ln2_out, d_h, Wseed, &acts, &w, &g);

    FFNContext c = { &acts, &w, Wseed };

    printf("ffn gradient check (T=%d d_model=%d d_ff=%d):\n", T, d_model, d_ff);
    double e_w2 = sweep_group("d_W2", W2->data, g_W2->data, d_ff * d_model, ffn_loss, &c);
    double e_b2 = sweep_group("d_b2", b2, g_b2, d_model, ffn_loss, &c);
    double e_w1 = sweep_group("d_W1", W1->data, g_W1->data, d_model * d_ff, ffn_loss, &c);
    double e_b1 = sweep_group("d_b1", b1, g_b1, d_ff, ffn_loss, &c);
    double e_ln = sweep_group("d_ln2_out", ln2_out->data, d_ln2_out->data, T * d_model, ffn_loss, &c);
    double worst = fmax(fmax(fmax(e_w2, e_b2), fmax(e_w1, e_b1)), e_ln);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 1e-2 ? "PASS" : "FAIL");

    //cleanup
    mat_free(ln2_out); mat_free(W1); mat_free(W2); mat_free(Wseed);
    mat_free(ffn_h); mat_free(ffn_out);
    mat_free(g_W1); mat_free(g_W2); mat_free(d_ln2_out); mat_free(d_h);
    free(b1); free(b2); free(g_b1); free(g_b2);
}


void gradient_check(void){
    check_layernorm();
    check_unembed();
    check_ffn();
}