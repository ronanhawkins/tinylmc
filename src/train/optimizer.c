#include "optimizer.h"
#include "../../config.h"
#include "../utils/memory.h"
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_in_parallel() 0
#endif

//step constants for helper functions
//inv_bc1/inv_bc2 and lr_inv_bc1 are hoisted reciprocals, the per-element loop
//then needs only multiplies instead of division
typedef struct {
    float lr, b1, b2, bc1, bc2;
    float inv_bc1, inv_bc2, lr_inv_bc1;
} AdamHyper;

//core per-element Adam update over a flat float array
static void adam_apply(float *p, const float *dp, float *m, float *v, int n, const AdamHyper *h){
    //fully disjoint per-element updates
    #pragma omp parallel for if(!omp_in_parallel() && (long)n >= OMP_ELEMENT_MIN_WORK)
    for (int i = 0; i < n; i++){
        //moment estimates
        m[i] = h->b1 * m[i] + (1.0f - h->b1) * dp[i];
        v[i] = h->b2 * v[i] + (1.0f - h->b2) * dp[i] * dp[i];
        //bias-corrected second moment
        float v_hat = v[i] * h->inv_bc2;
        //parameter step (lr/bc1 is pre-folded)
        p[i] -= h->lr_inv_bc1 * m[i] / (sqrtf(v_hat) + ADAM_EPS);
    }
}

//Apply adam to matrices
static void adam_apply_mat(Matrix *p, const Matrix *dp, Matrix *m, Matrix *v, const AdamHyper *h){
    adam_apply(p->data, dp->data, m->data, v->data, p->rows * p->cols, h);
}

//allocate m and v mirroring the weights, zero-init all, t=0
AdamState *adam_init(const TransformerConfig *cfg){
    AdamState *s = safe_malloc(sizeof(AdamState));
    //m and v are weight-shaped, model_alloc gives the exact layout
    s->m = model_alloc(cfg);
    s->v = model_alloc(cfg);
    //reuse the grad-zeroing walk
    model_grads_zero(s->m, cfg);
    model_grads_zero(s->v, cfg);
    s->t = 0;
    return s;
}

//one optimizer step: fold g into the moments, bias-correct, update w in place
void adam_step(TransformerWeights *w, const TransformerGrads *g, AdamState *s, const TransformerConfig *cfg, float lr){
    s->t += 1;

    AdamHyper h;
    h.lr  = lr;
    h.b1  = ADAM_B1;
    h.b2  = ADAM_B2;
    h.bc1 = 1.0f - powf(ADAM_B1, (float)s->t);   //first-moment bias correction
    h.bc2 = 1.0f - powf(ADAM_B2, (float)s->t);   //second-moment bias correction
    h.inv_bc1 = 1.0f / h.bc1;
    h.inv_bc2 = 1.0f / h.bc2;
    h.lr_inv_bc1 = lr * h.inv_bc1;

    TransformerWeights *m = s->m;
    TransformerWeights *v = s->v;

    for (int l = 0; l < cfg->n_layers; l++){
        //attention projections
        adam_apply_mat(w->attn_Wq[l], g->attn_Wq[l], m->attn_Wq[l], v->attn_Wq[l], &h);
        adam_apply_mat(w->attn_Wk[l], g->attn_Wk[l], m->attn_Wk[l], v->attn_Wk[l], &h);
        adam_apply_mat(w->attn_Wv[l], g->attn_Wv[l], m->attn_Wv[l], v->attn_Wv[l], &h);
        adam_apply_mat(w->attn_Wo[l], g->attn_Wo[l], m->attn_Wo[l], v->attn_Wo[l], &h);
        //attention layernorm scale/shift
        adam_apply(w->attn_ln_gamma[l], g->attn_ln_gamma[l], m->attn_ln_gamma[l], v->attn_ln_gamma[l], cfg->d_model, &h);
        adam_apply(w->attn_ln_beta[l], g->attn_ln_beta[l], m->attn_ln_beta[l], v->attn_ln_beta[l], cfg->d_model, &h);
        //ffn projections
        adam_apply_mat(w->ffn_W1[l], g->ffn_W1[l], m->ffn_W1[l], v->ffn_W1[l], &h);
        adam_apply_mat(w->ffn_W2[l], g->ffn_W2[l], m->ffn_W2[l], v->ffn_W2[l], &h);
        //ffn biases
        adam_apply(w->ffn_b1[l], g->ffn_b1[l], m->ffn_b1[l], v->ffn_b1[l], cfg->d_ff, &h);
        adam_apply(w->ffn_b2[l], g->ffn_b2[l], m->ffn_b2[l], v->ffn_b2[l], cfg->d_model, &h);
        //ffn layernorm scale/shift
        adam_apply(w->ffn_ln_gamma[l], g->ffn_ln_gamma[l], m->ffn_ln_gamma[l], v->ffn_ln_gamma[l], cfg->d_model, &h);
        adam_apply(w->ffn_ln_beta[l], g->ffn_ln_beta[l], m->ffn_ln_beta[l], v->ffn_ln_beta[l], cfg->d_model, &h);
    }

    //embeddings
    adam_apply_mat(w->token_embed, g->token_embed, m->token_embed, v->token_embed, &h);
    adam_apply_mat(w->pos_embed, g->pos_embed,   m->pos_embed,   v->pos_embed,   &h);

    //final layernorm scale/shift
    adam_apply(w->final_ln_gamma, g->final_ln_gamma, m->final_ln_gamma, v->final_ln_gamma, cfg->d_model, &h);
    adam_apply(w->final_ln_beta, g->final_ln_beta, m->final_ln_beta, v->final_ln_beta, cfg->d_model, &h);

    //output projection
    adam_apply_mat(w->unembed, g->unembed, m->unembed, v->unembed, &h);
}

//free m, v, and the state itself
void adam_free(AdamState *s, const TransformerConfig *cfg){
    model_free(s->m, cfg);
    model_free(s->v, cfg);
    free(s);
}