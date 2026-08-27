#include "attention.h"
#include <assert.h>
#include <math.h>

//self-attention function.
void attention_forward(int layer, int t0, int T, TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg, ForwardScratch *scratch){

    assert(cfg->d_model == cfg->n_heads * cfg->d_head);
    assert(t0 >= 0 && t0 < T);

    //number of new query rows
    int nq = T - t0;

    // query, key and value for the new rows only
    Matrix ln1 = mat_rows(acts->ln1_out[layer], t0, nq);
    Matrix Q   = mat_rows(acts->attn_Q[layer], t0, nq);
    Matrix K   = mat_rows(acts->attn_K[layer], t0, nq);
    Matrix V   = mat_rows(acts->attn_V[layer], t0, nq);
    mat_mul(&Q, &ln1, w->attn_Wq[layer]);
    mat_mul(&K, &ln1, w->attn_Wk[layer]);
    mat_mul(&V, &ln1, w->attn_Wv[layer]);

    //per head temporary storage
    Matrix Qh      = mat_top(scratch->attn_Qh, nq);
    Matrix Kh      = mat_top(scratch->attn_Kh, T);
    Matrix Vh      = mat_top(scratch->attn_Vh, T);
    Matrix headout = mat_top(scratch->attn_headout, nq);
    Matrix concat  = mat_top(scratch->attn_concat, nq);
    //scores is the [nq x T] compute region: narrow cols to T so its stride is T
    //(self-consistent within a head). the cache blocks below keep the seq_len stride.
    Matrix scores  = mat_top(scratch->attn_scores, nq);
    scores.cols = T;

    float inv_sqrt = 1.0f / sqrtf((float)cfg->d_head);

    //for each head
    for (int h = 0; h < cfg->n_heads; h++) {

        //new queries only
        for (int qi = 0; qi < nq; qi++){
            for (int e = 0; e < cfg->d_head; e++) {
                Qh.data[qi * cfg->d_head + e] =
                    acts->attn_Q[layer]->data[(t0 + qi) * cfg->d_model + h * cfg->d_head + e];
            }
        }
        //all kv
        for (int t = 0; t < T; t++){
            for (int e = 0; e < cfg->d_head; e++) {
                int src = t * cfg->d_model + h * cfg->d_head + e;
                int dst = t * cfg->d_head + e;
                Kh.data[dst] = acts->attn_K[layer]->data[src];
                Vh.data[dst] = acts->attn_V[layer]->data[src];
            }
        }

        //compute scores for the head, [nq x T] at stride T
        mat_mul_abt(&scores, &Qh, &Kh);
        mat_scale(&scores, inv_sqrt);

        //causal mask against the absolute query position, not the row within the block
        for (int qi = 0; qi < nq; qi++){
            int i = t0 + qi;
            for (int j = i + 1; j < T; j++) {
                scores.data[qi * T + j] = -1e9f;
            }
        }

        //cache pre-softmax scores
        for (int qi = 0; qi < nq; qi++) {
            for (int j = 0; j < T; j++) {
                acts->attn_scores[layer]->data[(h * cfg->seq_len + t0 + qi) * cfg->seq_len + j] =
                    scores.data[qi * T + j];
            }
        }

        //softmax
        mat_softmax(&scores);

        //cache post-softmax score
        for (int qi = 0; qi < nq; qi++) {
            for (int j = 0; j < T; j++) {
                acts->attn_weights[layer]->data[(h * cfg->seq_len + t0 + qi) * cfg->seq_len + j] =
                    scores.data[qi * T + j];
            }
        }

        //head_out, [nq x d_head]
        mat_mul(&headout, &scores, &Vh);
        for (int qi = 0; qi < nq; qi++) {
            for (int e = 0; e < cfg->d_head; e++) {
                concat.data[qi * cfg->d_model + h * cfg->d_head + e] =
                    headout.data[qi * cfg->d_head + e];
            }
        }
    }

    //output projection for the new rows
    Matrix out = mat_rows(acts->attn_out[layer], t0, nq);
    mat_mul(&out, &concat, w->attn_Wo[layer]);
}
