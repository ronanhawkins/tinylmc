#include "attention.h"
#include <assert.h>
#include <math.h>

//self-attention function
void attention_forward(int layer, TransformerActivations *acts, const TransformerWeights *w, const TransformerConfig *cfg){
    
    assert(cfg->d_model == cfg->n_heads * cfg->d_head);

    int T = cfg->seq_len;   //process the full sequence; see Phase 15 for partial-length generation

    // compute query, key, and value matrices for self-attention
    mat_mul(acts->attn_Q[layer], acts->ln1_out[layer], w->attn_Wq[layer]);
    mat_mul(acts->attn_K[layer], acts->ln1_out[layer], w->attn_Wk[layer]);
    mat_mul(acts->attn_V[layer], acts->ln1_out[layer], w->attn_Wv[layer]);

    //per head temporary working storage
    Matrix *Qh      = mat_alloc(T, cfg->d_head);
    Matrix *Kh      = mat_alloc(T, cfg->d_head);
    Matrix *Vh      = mat_alloc(T, cfg->d_head);
    Matrix *scores  = mat_alloc(T, T);
    Matrix *headout = mat_alloc(T, cfg->d_head);
    Matrix *concat  = mat_alloc(T, cfg->d_model);

    float inv_sqrt = 1.0f / sqrtf((float)cfg->d_head);

    //for each head
    for (int h = 0; h < cfg->n_heads; h++) {

        //copy head data to temporary space
        for (int t = 0; t < T; t++){
            for (int e = 0; e < cfg->d_head; e++) {
                int src = t * cfg->d_model + h * cfg->d_head + e;
                int dst = t * cfg->d_head + e;
                Qh->data[dst] = acts->attn_Q[layer]->data[src];
                Kh->data[dst] = acts->attn_K[layer]->data[src];
                Vh->data[dst] = acts->attn_V[layer]->data[src];
            }
        }

        //compute scores for the head
        mat_mul_abt(scores, Qh, Kh);
        mat_scale(scores, inv_sqrt);

        //causal mask (ensures pos i does not attend to position j where j > i)
        for (int i = 0; i < T; i++){
            for (int j = i + 1; j < T; j++) {
                scores->data[i * T + j] = -1e9f;
            }
        }

        //cache pre-softmax scores
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < T; j++) {
                acts->attn_scores[layer]->data[(h * cfg->seq_len + i) * cfg->seq_len + j] =
                    scores->data[i * T + j];
            }
        }

        //softmax
        mat_softmax(scores);

        //cache post-softmax score
        for (int i = 0; i < T; i++) {
            for (int j = 0; j < T; j++) {
                acts->attn_weights[layer]->data[(h * cfg->seq_len + i) * cfg->seq_len + j] =
                    scores->data[i * T + j];
            }
        }

        //head_out
        mat_mul(headout, scores, Vh);
        for (int t = 0; t < T; t++) {
            for (int e = 0; e < cfg->d_head; e++) {
                concat->data[t * cfg->d_model + h * cfg->d_head + e] =
                    headout->data[t * cfg->d_head + e];
            }
        }
    }

    //output projection
    mat_mul(acts->attn_out[layer], concat, w->attn_Wo[layer]);

    mat_free(Qh);
    mat_free(Kh);
    mat_free(Vh);
    mat_free(scores);
    mat_free(headout);
    mat_free(concat);
}