#include "attention.h"
#include <assert.h>
#include <math.h>

//self-attention function
void attention_forward(int layer, int T, TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg, ForwardScratch *scratch){

    assert(cfg->d_model == cfg->n_heads * cfg->d_head);

    // compute query, key, and value matrices for self-attention, first T rows only
    Matrix ln1 = mat_top(acts->ln1_out[layer], T);
    Matrix Q   = mat_top(acts->attn_Q[layer], T);
    Matrix K   = mat_top(acts->attn_K[layer], T);
    Matrix V   = mat_top(acts->attn_V[layer], T);
    mat_mul(&Q, &ln1, w->attn_Wq[layer]);
    mat_mul(&K, &ln1, w->attn_Wk[layer]);
    mat_mul(&V, &ln1, w->attn_Wv[layer]);

    //per head temporary working storage, viewed to the live T rows
    Matrix Qh      = mat_top(scratch->attn_Qh, T);
    Matrix Kh      = mat_top(scratch->attn_Kh, T);
    Matrix Vh      = mat_top(scratch->attn_Vh, T);
    Matrix headout = mat_top(scratch->attn_headout, T);
    Matrix concat  = mat_top(scratch->attn_concat, T);
    //scores is the [T x T] compute region: narrow cols to T too, so its stride is T
    //(self-consistent within a head). the cache blocks below keep the seq_len stride.
    Matrix scores  = mat_top(scratch->attn_scores, T);
    scores.cols = T;

    float inv_sqrt = 1.0f / sqrtf((float)cfg->d_head);

    //for each head
    for (int h = 0; h < cfg->n_heads; h++) {

        //copy head data to temporary space
        for (int t = 0; t < T; t++){
            for (int e = 0; e < cfg->d_head; e++) {
                int src = t * cfg->d_model + h * cfg->d_head + e;
                int dst = t * cfg->d_head + e;
                Qh.data[dst] = acts->attn_Q[layer]->data[src];
                Kh.data[dst] = acts->attn_K[layer]->data[src];
                Vh.data[dst] = acts->attn_V[layer]->data[src];
            }
        }

        //compute scores for the head, [T x T] at stride T
        mat_mul_abt(&scores, &Qh, &Kh);
        mat_scale(&scores, inv_sqrt);

        //causal mask (ensures pos i does not attend to position j where j > i)
        for (int i = 0; i < T; i++){
            for (int j = i + 1; j < T; j++) {
                scores.data[i * T + j] = -1e9f;
            }
        }

        //cache pre-softmax scores (cache block stride stays cfg->seq_len, region is T x T)
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < T; j++) {
                acts->attn_scores[layer]->data[(h * cfg->seq_len + i) * cfg->seq_len + j] =
                    scores.data[i * T + j];
            }
        }

        //softmax
        mat_softmax(&scores);

        //cache post-softmax score
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < T; j++) {
                acts->attn_weights[layer]->data[(h * cfg->seq_len + i) * cfg->seq_len + j] =
                    scores.data[i * T + j];
            }
        }

        //head_out, [T x d_head]
        mat_mul(&headout, &scores, &Vh);
        for (int t = 0; t < T; t++) {
            for (int e = 0; e < cfg->d_head; e++) {
                concat.data[t * cfg->d_model + h * cfg->d_head + e] =
                    headout.data[t * cfg->d_head + e];
            }
        }
    }

    //output projection, first T rows
    Matrix out = mat_top(acts->attn_out[layer], T);
    mat_mul(&out, &concat, w->attn_Wo[layer]);
}