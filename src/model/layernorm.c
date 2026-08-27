#include "layernorm.h"
#include <assert.h>


void layernorm_forward(int layer_idx, LNType type, const Matrix *x, int t0, int T, TransformerActivations *acts, const TransformerWeights *w){

    const float *gamma;
    const float *beta;
    Matrix *out;
    float *mean_buf;
    float *rstd_buf;
    
    switch (type){
        case LN_ATT:
            gamma    = w->attn_ln_gamma[layer_idx];
            beta     = w->attn_ln_beta[layer_idx];
            out      = acts->ln1_out[layer_idx];
            mean_buf = acts->ln1_mean[layer_idx];
            rstd_buf = acts->ln1_rstd[layer_idx];
            break;
        case LN_FFN:
            gamma    = w->ffn_ln_gamma[layer_idx];
            beta     = w->ffn_ln_beta[layer_idx];
            out      = acts->ln2_out[layer_idx];
            mean_buf = acts->ln2_mean[layer_idx];
            rstd_buf = acts->ln2_rstd[layer_idx];
            break;
        case LN_FINAL:
            gamma    = w->final_ln_gamma;
            beta     = w->final_ln_beta;
            out      = acts->final_ln_out;
            mean_buf = acts->final_ln_mean;
            rstd_buf = acts->final_ln_rstd;
            break;
        default:
            assert(0 && "unknown LNType");
            return;
    }
    // normalize only the first T rows; mean/rstd for rows >= T are left untouched
    Matrix xv   = mat_rows(x, t0, T - t0);
    Matrix outv = mat_rows(out, t0, T - t0);
    mat_layernorm(&outv, &xv, gamma, beta, mean_buf + t0, rstd_buf + t0);
}