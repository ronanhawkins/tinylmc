#include "../utils/memory.h"
#include "../utils/random.h"
#include "backward.h"
#include "grad_check.h"
#include "../model/ffn.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../model/attention.h"

// SHARED FUNCTIONS

//loss callback, each component defines its own, receiving its own context
typedef double (*loss_fn_t)(const void *ctx);

//numerical grads (finite differences) vs analytical grads (backward pass)
//returns max relative error
static double sweep_group(const char *name, float *params, const float *grads, int n, loss_fn_t loss, const void *ctx){
    const float eps = 1e-3f;
    double max_rel = 0.0;
    double max_numerical = 0.0f;
    double max_analytical = 0.0f;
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
        //prevent really small values from screwing up ratios
        if (rel > max_rel && fabs(numerical) > 4e-2 && fabs(analytical) > 4e-2 ){
            max_analytical = analytical; 
            max_numerical = numerical; 
            max_rel = rel;
        }
    }
    printf("  %-11s max relative error: %.3e\n analytical: %.3e, numerical: %.3e\n", name, max_rel, max_analytical, max_numerical);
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
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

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
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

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
    //sequence length to run the forward at
    int T;
} FFNContext;

//fake loss L = sum(ffn_out .* W), so dL/dffn_out == W
//recomputes the full FFN
static double ffn_loss(const void *ctx){
    const FFNContext *c = ctx;
    //writes acts->ffn_h[0], acts->ffn_out[0]
    ffn_forward(0, c->T, c->acts, c->w);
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
    int T = 8, d_model = 16, d_ff = 32;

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
    ffn_forward(0, T, &acts, &w);
    ffn_backward(0, d_ln2_out, d_h, Wseed, &acts, &w, &g);

    FFNContext c = { &acts, &w, Wseed, T };

    printf("ffn gradient check (T=%d d_model=%d d_ff=%d):\n", T, d_model, d_ff);
    double e_w2 = sweep_group("d_W2", W2->data, g_W2->data, d_ff * d_model, ffn_loss, &c);
    double e_b2 = sweep_group("d_b2", b2, g_b2, d_model, ffn_loss, &c);
    double e_w1 = sweep_group("d_W1", W1->data, g_W1->data, d_model * d_ff, ffn_loss, &c);
    double e_b1 = sweep_group("d_b1", b1, g_b1, d_ff, ffn_loss, &c);
    double e_ln = sweep_group("d_ln2_out", ln2_out->data, d_ln2_out->data, T * d_model, ffn_loss, &c);
    double worst = fmax(fmax(fmax(e_w2, e_b2), fmax(e_w1, e_b1)), e_ln);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    //cleanup
    mat_free(ln2_out); mat_free(W1); mat_free(W2); mat_free(Wseed);
    mat_free(ffn_h); mat_free(ffn_out);
    mat_free(g_W1); mat_free(g_W2); mat_free(d_ln2_out); mat_free(d_h);
    free(b1); free(b2); free(g_b1); free(g_b2);
}

// ATTENTION CHECK

typedef struct {
    //holds ln1_out (input), attn_Q/K/V, scores, weights, attn_out
    TransformerActivations *acts;
    //holds attn_Wq/Wk/Wv/Wo
    TransformerWeights *w;
    TransformerConfig *cfg;
    //forward scratch, needed to recompute attention
    ForwardScratch *fscratch;
    //fake upstream grad on attn_out, doubles as d_attn_out seed
    Matrix *W;
} AttnContext;

//fake loss L = sum(attn_out .* W), so dL/dattn_out == W
//recomputes the full attention forward
static double attention_loss(const void *ctx){
    const AttnContext *c = ctx;
    attention_forward(0, c->cfg->seq_len, c->acts, c->w, c->cfg, c->fscratch);
    const Matrix *out = c->acts->attn_out[0];
    double L = 0.0;
    int n = out->rows * out->cols;
    for (int i = 0; i < n; i++){
        L += (double)out->data[i] * (double)c->W->data[i];
    }
    return L;
}

//gradient checking for attention
static void check_attention(void){
    rng_seed(31337);
    TransformerConfig cfg = {0};
    cfg.seq_len = 4; cfg.d_model = 8; cfg.n_heads = 2; cfg.d_head = 4; cfg.n_layers = 1;
    int T = cfg.seq_len, d_model = cfg.d_model;

    //input
    Matrix *ln1_out = mat_alloc(T, d_model);
    //weights, kept small so scores stay moderate and softmax doesn't saturate
    Matrix *Wq = mat_alloc(d_model, d_model);
    Matrix *Wk = mat_alloc(d_model, d_model);
    Matrix *Wv = mat_alloc(d_model, d_model);
    Matrix *Wo = mat_alloc(d_model, d_model);
    //grad on attn_out
    Matrix *Wseed = mat_alloc(T, d_model);
    for (int i = 0; i < T * d_model; i++) ln1_out->data[i] = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < d_model * d_model; i++){
        Wq->data[i] = rng_normal(0.0f, 0.3f);
        Wk->data[i] = rng_normal(0.0f, 0.3f);
        Wv->data[i] = rng_normal(0.0f, 0.3f);
        Wo->data[i] = rng_normal(0.0f, 0.3f);
    }
    for (int i = 0; i < T * d_model; i++) Wseed->data[i] = rng_normal(0.0f, 1.0f);

    //forward caches
    Matrix *attn_Q = mat_alloc(T, d_model);
    Matrix *attn_K = mat_alloc(T, d_model);
    Matrix *attn_V = mat_alloc(T, d_model);
    Matrix *attn_scores  = mat_alloc(cfg.n_heads * T, T);
    Matrix *attn_weights = mat_alloc(cfg.n_heads * T, T);
    Matrix *attn_out = mat_alloc(T, d_model);

    //analytical outputs
    Matrix *g_Wq = mat_alloc(d_model, d_model);
    Matrix *g_Wk = mat_alloc(d_model, d_model);
    Matrix *g_Wv = mat_alloc(d_model, d_model);
    Matrix *g_Wo = mat_alloc(d_model, d_model);
    Matrix *d_ln1_out = mat_alloc(T, d_model);

    //scratch (real alloc functions, sized from cfg)
    ForwardScratch *fscratch = scratch_alloc(&cfg);
    AttnBackwardScratch *bs = attn_back_scratch_alloc(&cfg);

    //partial structs, &local gives a 1 element array (only layer 0 is used)
    TransformerActivations acts = {0};
    acts.ln1_out = &ln1_out;
    acts.attn_Q = &attn_Q; acts.attn_K = &attn_K; acts.attn_V = &attn_V;
    acts.attn_scores = &attn_scores; acts.attn_weights = &attn_weights;
    acts.attn_out = &attn_out;
    TransformerWeights w = {0};
    w.attn_Wq = &Wq; w.attn_Wk = &Wk; w.attn_Wv = &Wv; w.attn_Wo = &Wo;
    TransformerGrads g = {0};
    g.attn_Wq = &g_Wq; g.attn_Wk = &g_Wk; g.attn_Wv = &g_Wv; g.attn_Wo = &g_Wo;

    //analytical first, clean forward populates Q/K/V/weights caches, then backward,
    //before the sweep clobbers them through attention_loss
    attention_forward(0, T, &acts, &w, &cfg, fscratch);
    attention_backward(0, d_ln1_out, Wseed, &acts, &w, &cfg, &g, bs);

    AttnContext c = { &acts, &w, &cfg, fscratch, Wseed };

    printf("attention gradient check (T=%d d_model=%d n_heads=%d d_head=%d):\n", T, d_model, cfg.n_heads, cfg.d_head);
    double e_q = sweep_group("d_Wq", Wq->data, g_Wq->data, d_model * d_model, attention_loss, &c);
    double e_k = sweep_group("d_Wk", Wk->data, g_Wk->data, d_model * d_model, attention_loss, &c);
    double e_v = sweep_group("d_Wv", Wv->data, g_Wv->data, d_model * d_model, attention_loss, &c);
    double e_o = sweep_group("d_Wo", Wo->data, g_Wo->data, d_model * d_model, attention_loss, &c);
    double e_ln = sweep_group("d_ln1_out", ln1_out->data, d_ln1_out->data, T * d_model, attention_loss, &c);
    double worst = fmax(fmax(fmax(e_q, e_k), fmax(e_v, e_o)), e_ln);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    //cleanup
    mat_free(ln1_out); mat_free(Wq); mat_free(Wk); mat_free(Wv); mat_free(Wo); mat_free(Wseed);
    mat_free(attn_Q); mat_free(attn_K); mat_free(attn_V);
    mat_free(attn_scores); mat_free(attn_weights); mat_free(attn_out);
    mat_free(g_Wq); mat_free(g_Wk); mat_free(g_Wv); mat_free(g_Wo); mat_free(d_ln1_out);
    scratch_free(fscratch); attn_back_scratch_free(bs);
}

// LAYERNORM WRAPPER CHECK

typedef struct {
    Matrix *x, *W;
    TransformerActivations *acts;
    TransformerWeights *w;
    LNType type;
    //which cached output this type writes to
    Matrix *ln_out;
    //sequence length to run the forward at
    int T;
} LNWrapContext;

//L = sum(ln_out .* W); recomputes the forward so perturbations bite
static double ln_wrap_loss(const void *ctx){
    const LNWrapContext *c = ctx;
    layernorm_forward(0, c->type, c->x, c->T, c->acts, c->w);
    double L = 0.0;
    int n = c->ln_out->rows * c->ln_out->cols;
    for (int i = 0; i < n; i++)
        L += (double)c->ln_out->data[i] * (double)c->W->data[i];
    return L;
}

static void check_ln_wrapper(void){
    rng_seed(24601);
    int T = 8, d_model = 16;

    Matrix *x = mat_alloc(T, d_model);
    Matrix *W = mat_alloc(T, d_model);
    for (int i = 0; i < T * d_model; i++){
        x->data[i] = rng_normal(0.0f, 1.0f);
        W->data[i] = rng_normal(0.0f, 1.0f);
    }
    float *gamma = safe_malloc((size_t)d_model * sizeof(float));
    float *beta  = safe_malloc((size_t)d_model * sizeof(float));
    for (int j = 0; j < d_model; j++){
        gamma[j] = rng_normal(1.0f, 0.5f);
        beta[j]  = rng_normal(0.0f, 0.5f);
    }

    //forward caches
    Matrix *ln_out = mat_alloc(T, d_model);
    float *mean = safe_malloc((size_t)T * sizeof(float));
    float *rstd = safe_malloc((size_t)T * sizeof(float));

    //analytical outputs (dgamma/dbeta start zeroed, wrapper accumulates)
    Matrix *dx = mat_alloc(T, d_model);
    float *dgamma = safe_calloc((size_t)d_model, sizeof(float));
    float *dbeta  = safe_calloc((size_t)d_model, sizeof(float));

    //LN_ATT routes through the ln1_* / attn_ln_* slots
    TransformerActivations acts = {0};
    acts.ln1_out = &ln_out; acts.ln1_mean = &mean; acts.ln1_rstd = &rstd;
    TransformerWeights w = {0};
    w.attn_ln_gamma = &gamma; w.attn_ln_beta = &beta;
    TransformerGrads g = {0};
    g.attn_ln_gamma = &dgamma; g.attn_ln_beta = &dbeta;

    //analytical first: forward fills ln_out + mean/rstd, then wrapper backward,
    //before the sweep clobbers mean/rstd through ln_wrap_loss
    layernorm_forward(0, LN_ATT, x, T, &acts, &w);
    layernorm_backward(0, LN_ATT, dx, W, x, &acts, &g, &w);

    LNWrapContext c = { x, W, &acts, &w, LN_ATT, ln_out, T };

    printf("layernorm wrapper check (LN_ATT, T=%d d_model=%d):\n", T, d_model);
    double e_x = sweep_group("dx",     x->data, dx->data, T * d_model, ln_wrap_loss, &c);
    double e_g = sweep_group("dgamma", gamma, dgamma, d_model, ln_wrap_loss, &c);
    double e_b = sweep_group("dbeta",  beta,  dbeta,  d_model, ln_wrap_loss, &c);
    double worst = fmax(fmax(e_x, e_g), e_b);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    //cleanup
    mat_free(x); mat_free(W); mat_free(ln_out); mat_free(dx);
    free(gamma); free(beta); free(mean); free(rstd); free(dgamma); free(dbeta);
}

static void check_ln_wrapper_final(void){
    rng_seed(11235);
    int T = 8, d_model = 16;

    Matrix *x = mat_alloc(T, d_model);
    Matrix *W = mat_alloc(T, d_model);
    for (int i = 0; i < T * d_model; i++){
        x->data[i] = rng_normal(0.0f, 1.0f);
        W->data[i] = rng_normal(0.0f, 1.0f);
    }
    float *gamma = safe_malloc((size_t)d_model * sizeof(float));
    float *beta  = safe_malloc((size_t)d_model * sizeof(float));
    for (int j = 0; j < d_model; j++){
        gamma[j] = rng_normal(1.0f, 0.5f);
        beta[j]  = rng_normal(0.0f, 0.5f);
    }

    Matrix *ln_out = mat_alloc(T, d_model);
    float *mean = safe_malloc((size_t)T * sizeof(float));
    float *rstd = safe_malloc((size_t)T * sizeof(float));

    Matrix *dx = mat_alloc(T, d_model);
    float *dgamma = safe_calloc((size_t)d_model, sizeof(float));
    float *dbeta  = safe_calloc((size_t)d_model, sizeof(float));

    //LN_FINAL routes through the singleton final_ln_* slots -- direct fields, no &
    TransformerActivations acts = {0};
    acts.final_ln_out = ln_out; acts.final_ln_mean = mean; acts.final_ln_rstd = rstd;
    TransformerWeights w = {0};
    w.final_ln_gamma = gamma; w.final_ln_beta = beta;
    TransformerGrads g = {0};
    g.final_ln_gamma = dgamma; g.final_ln_beta = dbeta;

    layernorm_forward(0, LN_FINAL, x, T, &acts, &w);
    layernorm_backward(0, LN_FINAL, dx, W, x, &acts, &g, &w);

    LNWrapContext c = { x, W, &acts, &w, LN_FINAL, ln_out, T };

    printf("layernorm wrapper check (LN_FINAL, T=%d d_model=%d):\n", T, d_model);
    double e_x = sweep_group("dx",     x->data, dx->data, T * d_model, ln_wrap_loss, &c);
    double e_g = sweep_group("dgamma", gamma, dgamma, d_model, ln_wrap_loss, &c);
    double e_b = sweep_group("dbeta",  beta,  dbeta,  d_model, ln_wrap_loss, &c);
    double worst = fmax(fmax(e_x, e_g), e_b);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    mat_free(x); mat_free(W); mat_free(ln_out); mat_free(dx);
    free(gamma); free(beta); free(mean); free(rstd); free(dgamma); free(dbeta);
}

// EMBED CHECK

typedef struct {
    Matrix *token_embed;   //weight table [vocab x d_model]
    Matrix *pos_embed;     //weight table [T x d_model]
    Matrix *out;           //forward scratch [T x d_model]
    Matrix *W;             //fake upstream grad, doubles as d_embed seed
    const int *tokens;
    int T;
} EmbedContext;

//forward: out[t] = token_embed[tokens[t]] + pos_embed[t];  L = sum(out .* W)
static double embed_loss(const void *ctx){
    const EmbedContext *c = ctx;
    int d_model = c->out->cols;
    for (int t = 0; t < c->T; t++){
        const float *tok = c->token_embed->data + c->tokens[t] * d_model;
        const float *pos = c->pos_embed->data   + t * d_model;
        float *o = c->out->data + t * d_model;
        for (int e = 0; e < d_model; e++) o[e] = tok[e] + pos[e];
    }
    double L = 0.0;
    int n = c->out->rows * c->out->cols;
    for (int i = 0; i < n; i++)
        L += (double)c->out->data[i] * (double)c->W->data[i];
    return L;
}

static void check_embed(void){
    rng_seed(8080);
    int T = 6, d_model = 8, vocab = 5;

    //tokens deliberately repeat id 2 (positions 1 and 4) to exercise the scatter-add
    int tokens[6] = { 0, 2, 4, 1, 2, 3 };

    Matrix *token_embed = mat_alloc(vocab, d_model);
    Matrix *pos_embed   = mat_alloc(T, d_model);
    Matrix *W           = mat_alloc(T, d_model);   //d_embed seed
    for (int i = 0; i < vocab * d_model; i++) token_embed->data[i] = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < T * d_model; i++)     pos_embed->data[i]   = rng_normal(0.0f, 1.0f);
    for (int i = 0; i < T * d_model; i++)     W->data[i]           = rng_normal(0.0f, 1.0f);

    Matrix *out = mat_alloc(T, d_model);   //forward scratch

    //analytical outputs (grads start zeroed, embed_backward accumulates)
    Matrix *g_token = mat_calloc(vocab, d_model);
    Matrix *g_pos   = mat_calloc(T, d_model);

    TransformerGrads g = {0};
    g.token_embed = g_token; g.pos_embed = g_pos;

    //analytical: d_embed seed = W
    embed_backward(&g, W, tokens, T);

    EmbedContext c = { token_embed, pos_embed, out, W, tokens, T };

    printf("embed gradient check (T=%d d_model=%d vocab=%d):\n", T, d_model, vocab);
    double e_t = sweep_group("d_token", token_embed->data, g_token->data, vocab * d_model, embed_loss, &c);
    double e_p = sweep_group("d_pos",   pos_embed->data,   g_pos->data,   T * d_model,     embed_loss, &c);
    double worst = fmax(e_t, e_p);
    printf("worst: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    mat_free(token_embed); mat_free(pos_embed); mat_free(W); mat_free(out);
    mat_free(g_token); mat_free(g_pos);
}

// WHOLE-MODEL CHECK

typedef struct {
    TransformerActivations *acts;
    const int *tokens, *targets;
    int T;
    const TransformerWeights *w;
    const TransformerConfig *cfg;
    ForwardScratch *fs;
    // throwaway grad_logits buffer for cross_entropy
    Matrix *scratch_grad;
} ModelContext;

//real loss: full forward + cross-entropy (this validates the actual seed too)
static double model_loss(const void *ctx){
    const ModelContext *c = ctx;
    float loss;
    model_forward(c->acts, c->tokens, c->T, c->w, c->cfg, c->fs);
    cross_entropy_loss(&loss, c->scratch_grad, c->acts->logits, c->targets, c->T, 1.0f / (float)c->T);
    return (double)loss;
}

//sample n_samples random elements of one weight tensor and check each
static double sample_group(const char *name, float *params, const float *grads, int n, int n_samples, const ModelContext *c){
    const float eps = 1e-3f;
    double max_rel = 0.0, worst_num = 0.0, worst_anal = 0.0;
    int checked = 0;
    for (int s = 0; s < n_samples; s++){
        int k = rand() % n;
        float orig = params[k];
        params[k] = orig + eps; double Lp = model_loss(c);
        params[k] = orig - eps; double Lm = model_loss(c);
        params[k] = orig;
        double numerical  = (Lp - Lm) / (2.0 * (double)eps);
        double analytical = (double)grads[k];
        //skip near-zero grads: relative error is meaningless there
        if (fabs(numerical) < 1e-2 && fabs(analytical) < 1e-2) continue;
        checked++;
        double denom = fmax(fmax(fabs(numerical), fabs(analytical)), 1e-8);
        double rel = fabs(numerical - analytical) / denom;
        if (rel > max_rel){ max_rel = rel; worst_num = numerical; worst_anal = analytical; }
    }
    printf("  %-14s max rel: %.3e  (checked %d/%d, worst anal=%.3e num=%.3e)\n",
           name, max_rel, checked, n_samples, worst_anal, worst_num);
    return max_rel;
}

static void check_model(void){
    rng_seed(999);
    TransformerConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 16; cfg.d_ff = 32;
    cfg.n_heads = 2; cfg.d_head = 8; cfg.n_layers = 2; cfg.seq_len = 8;
    int T = cfg.seq_len, V = cfg.vocab_size;

    TransformerWeights *w = model_alloc(&cfg);
    model_init_weights(w, &cfg);
    // grads mirror weights
    TransformerGrads *g = model_alloc(&cfg);
    TransformerActivations *acts = model_acts_alloc(&cfg);
    ForwardScratch *fs = scratch_alloc(&cfg);
    BackwardScratch *bs = backward_scratch_alloc(&cfg);

    int *tokens  = safe_malloc((size_t)T * sizeof(int));
    int *targets = safe_malloc((size_t)T * sizeof(int));
    for (int t = 0; t < T; t++){
        tokens[t]  = (int)(rng_uniform() * V);  if (tokens[t]  >= V) tokens[t]  = V - 1;
        targets[t] = (int)(rng_uniform() * V);  if (targets[t] >= V) targets[t] = V - 1;
    }
    Matrix *grad_logits = mat_alloc(T, V);

    //analytical: clean forward, loss, zero grads, one backward pass
    float loss;
    model_forward(acts, tokens, T, w, &cfg, fs);
    cross_entropy_loss(&loss, grad_logits, acts->logits, targets, T, 1.0f / (float)T);
    model_grads_zero(g, &cfg);
    model_backward(g, acts, tokens, T, w, &cfg, bs, grad_logits);

    printf("whole-model gradient check (tiny cfg), loss=%.4f  (log(V)=%.4f):\n",
           loss, logf((float)V));

    ModelContext c = { acts, tokens, targets, T, w, &cfg, fs, grad_logits };

    double worst = 0.0, e;
    int ns = 8;   //samples per tensor
    e = sample_group("token_embed", w->token_embed->data, g->token_embed->data, V * cfg.d_model, ns, &c); worst = fmax(worst, e);
    e = sample_group("pos_embed", w->pos_embed->data, g->pos_embed->data, T * cfg.d_model, ns, &c); worst = fmax(worst, e);
    e = sample_group("unembed", w->unembed->data, g->unembed->data, cfg.d_model * V, ns, &c); worst = fmax(worst, e);
    e = sample_group("final_ln_g", w->final_ln_gamma, g->final_ln_gamma, cfg.d_model, ns, &c); worst = fmax(worst, e);
    e = sample_group("final_ln_b", w->final_ln_beta, g->final_ln_beta, cfg.d_model, ns, &c); worst = fmax(worst, e);
    for (int l = 0; l < cfg.n_layers; l++){
        char nm[32];
        snprintf(nm, sizeof nm, "attn_Wq[%d]", l); e = sample_group(nm, w->attn_Wq[l]->data, g->attn_Wq[l]->data, cfg.d_model * cfg.d_model, ns, &c); worst = fmax(worst, e);
        snprintf(nm, sizeof nm, "attn_Wo[%d]", l); e = sample_group(nm, w->attn_Wo[l]->data, g->attn_Wo[l]->data, cfg.d_model * cfg.d_model, ns, &c); worst = fmax(worst, e);
        snprintf(nm, sizeof nm, "attn_ln_g[%d]", l); e = sample_group(nm, w->attn_ln_gamma[l], g->attn_ln_gamma[l], cfg.d_model, ns, &c); worst = fmax(worst, e);
        snprintf(nm, sizeof nm, "ffn_W1[%d]", l); e = sample_group(nm, w->ffn_W1[l]->data, g->ffn_W1[l]->data, cfg.d_model * cfg.d_ff, ns, &c); worst = fmax(worst, e);
        snprintf(nm, sizeof nm, "ffn_W2[%d]", l); e = sample_group(nm, w->ffn_W2[l]->data, g->ffn_W2[l]->data, cfg.d_ff * cfg.d_model, ns, &c); worst = fmax(worst, e);
        snprintf(nm, sizeof nm, "ffn_b1[%d]", l); e = sample_group(nm, w->ffn_b1[l], g->ffn_b1[l], cfg.d_ff, ns, &c); worst = fmax(worst, e);
    }

    printf("worst overall: %.3e  ->  %s\n\n", worst, worst < 3e-2 ? "PASS" : "RECHECK");

    model_free(w, &cfg); model_free(g, &cfg); model_acts_free(acts, &cfg);
    scratch_free(fs); backward_scratch_free(bs);
    free(tokens); free(targets); mat_free(grad_logits);
}

//check that accumulation works (mat_mul_atb_acc)
static void check_accum(void){
    rng_seed(676767);
    TransformerConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 16; cfg.d_ff = 32;
    cfg.n_heads = 2; cfg.d_head = 8; cfg.n_layers = 2; cfg.seq_len = 8;
    int T = cfg.seq_len, V = cfg.vocab_size;
 
    TransformerWeights *w = model_alloc(&cfg);
    model_init_weights(w, &cfg);
    TransformerGrads *g = model_alloc(&cfg);
    TransformerActivations *acts = model_acts_alloc(&cfg);
    ForwardScratch *fs = scratch_alloc(&cfg);
    BackwardScratch *bs = backward_scratch_alloc(&cfg);
 
    int *tokens  = safe_malloc((size_t)T * sizeof(int));
    int *targets = safe_malloc((size_t)T * sizeof(int));
    for (int t = 0; t < T; t++){
        tokens[t]  = (int)(rng_uniform() * V);  if (tokens[t]  >= V) tokens[t]  = V - 1;
        targets[t] = (int)(rng_uniform() * V);  if (targets[t] >= V) targets[t] = V - 1;
    }
    Matrix *grad_logits = mat_alloc(T, V);
 
    //one clean forward, both backward passes below read this same acts
    float loss;
    model_forward(acts, tokens, T, w, &cfg, fs);
    cross_entropy_loss(&loss, grad_logits, acts->logits, targets, T, 1.0f / (float)T);

    //element 0 of each site the accumulation fix touched
    float *site[9]; const char *nm[9]; int n = 0;
    #define S(p,name) do{ site[n] = (p); nm[n] = (name); n++; }while(0)
    S(&g->unembed->data[0],    "unembed");
    S(&g->ffn_W2[0]->data[0],  "ffn_W2");
    S(&g->ffn_W1[0]->data[0],  "ffn_W1");
    S(&g->ffn_b2[0][0],        "ffn_b2");
    S(&g->ffn_b1[0][0],        "ffn_b1");
    S(&g->attn_Wo[0]->data[0], "attn_Wo");
    S(&g->attn_Wq[0]->data[0], "attn_Wq");
    S(&g->attn_Wk[0]->data[0], "attn_Wk");
    S(&g->attn_Wv[0]->data[0], "attn_Wv");
    #undef S
 
    //pass 1 onto a freshly zeroed buffer -> record the 1x value
    model_grads_zero(g, &cfg);
    model_backward(g, acts, tokens, T, w, &cfg, bs, grad_logits);
    float one[9];
    for (int i = 0; i < n; i++) one[i] = *site[i];
 
    //pass 2, no zero between -> must be exactly 2x (bit-exact)
    model_backward(g, acts, tokens, T, w, &cfg, bs, grad_logits);
 
    printf("accumulation check (tiny cfg):\n");
    int fail = 0;
    for (int i = 0; i < n; i++){
        //a sampled elem could legitimately be 0
        if (one[i] == 0.0f){
            printf("  %-8s inconclusive (elem 0 is zero)\n", nm[i]);
            continue;
        }
        if (*site[i] != 2.0f * one[i]){
            printf("  %-8s FAIL  %g -> %g\n", nm[i], one[i], *site[i]);
            fail = 1;
        }
    }
    printf("%s\n\n", fail ? "  -> FAIL" : "  -> PASS (all sampled sites doubled exactly)");
 
    model_free(w, &cfg); model_free(g, &cfg); model_acts_free(acts, &cfg);
    scratch_free(fs); backward_scratch_free(bs);
    free(tokens); free(targets); mat_free(grad_logits);
}

void gradient_check(void){
    check_layernorm();
    check_unembed();
    check_ffn();
    check_attention();
    //ln_att
    check_ln_wrapper();
    //ln_final
    check_ln_wrapper_final();
    check_embed();
    check_model();
    check_accum();
}