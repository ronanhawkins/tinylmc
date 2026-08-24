#include "quantize.h"
#include "../utils/memory.h"
#include "../../config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

//quant_id used to ensure same quant method was used, change when quant architecture is changed
#define QUANT_ID "SLMQ02"

//number of tensors: 2 embeddings + 12 per layer + 2 final ln + 1 unembed
#define TENSOR_COUNT(cfg) (5 + 12 * (cfg)->n_layers)

//list every weight tensor as (pointer, length, quantize?). the writer and the reader
//both walk this same order, so there is only one place the layout is defined.
//q = 0 means the tensor is stored as plain float32: layernorm gamma/beta and the FFN
//biases are only a handful of values but they apply at every position, so the accuracy
//is worth far more than the few bytes saved.
static int tensor_list(const TransformerWeights *w, const TransformerConfig *cfg, float **p, size_t *n, int *q){
    int t = 0;
    p[t] = w->token_embed->data; n[t] = (size_t)cfg->vocab_size * cfg->d_model; q[t++] = 1;
    p[t] = w->pos_embed->data;   n[t] = (size_t)cfg->seq_len   * cfg->d_model; q[t++] = 1;
    for (int l = 0; l < cfg->n_layers; l++){
        p[t] = w->attn_Wq[l]->data; n[t] = (size_t)cfg->d_model * cfg->d_model; q[t++] = 1;
        p[t] = w->attn_Wk[l]->data; n[t] = (size_t)cfg->d_model * cfg->d_model; q[t++] = 1;
        p[t] = w->attn_Wv[l]->data; n[t] = (size_t)cfg->d_model * cfg->d_model; q[t++] = 1;
        p[t] = w->attn_Wo[l]->data; n[t] = (size_t)cfg->d_model * cfg->d_model; q[t++] = 1;
        p[t] = w->attn_ln_gamma[l]; n[t] = (size_t)cfg->d_model;                q[t++] = 0;
        p[t] = w->attn_ln_beta[l];  n[t] = (size_t)cfg->d_model;                q[t++] = 0;
        p[t] = w->ffn_W1[l]->data;  n[t] = (size_t)cfg->d_model * cfg->d_ff;    q[t++] = 1;
        p[t] = w->ffn_b1[l];        n[t] = (size_t)cfg->d_ff;                   q[t++] = 0;
        p[t] = w->ffn_W2[l]->data;  n[t] = (size_t)cfg->d_ff * cfg->d_model;    q[t++] = 1;
        p[t] = w->ffn_b2[l];        n[t] = (size_t)cfg->d_model;                q[t++] = 0;
        p[t] = w->ffn_ln_gamma[l];  n[t] = (size_t)cfg->d_model;                q[t++] = 0;
        p[t] = w->ffn_ln_beta[l];   n[t] = (size_t)cfg->d_model;                q[t++] = 0;
    }
    p[t] = w->final_ln_gamma; n[t] = (size_t)cfg->d_model;                  q[t++] = 0;
    p[t] = w->final_ln_beta;  n[t] = (size_t)cfg->d_model;                  q[t++] = 0;
    p[t] = w->unembed->data;  n[t] = (size_t)cfg->d_model * cfg->vocab_size; q[t++] = 1;
    return t;
}

//append the low `bits` bits of v at bit offset *pos (buffer must start zeroed)
static void bits_put(unsigned char *buf, size_t *pos, unsigned int v, int bits){
    for (int i = 0; i < bits; i++, (*pos)++){
        if ((v >> i) & 1u) buf[*pos >> 3] |= (unsigned char)(1u << (*pos & 7));
    }
}

//read back `bits` bits from bit offset *pos
static unsigned int bits_get(const unsigned char *buf, size_t *pos, int bits){
    unsigned int v = 0;
    for (int i = 0; i < bits; i++, (*pos)++){
        if ((buf[*pos >> 3] >> (*pos & 7)) & 1u) v |= 1u << i;
    }
    return v;
}

//symmetric per-tensor scale: the largest magnitude maps onto the largest int
static float tensor_scale(const float *v, size_t n, int qmax){
    float absmax = 0.0f;
    for (size_t i = 0; i < n; i++){
        float a = fabsf(v[i]);
        if (a > absmax) absmax = a;
    }
    //an all-zero tensor has no scale to speak of, just avoid dividing by zero
    return absmax > 0.0f ? absmax / (float)qmax : 1.0f;
}

//write one tensor: its scale, then every value packed into `bits` bits
static void write_tensor(FILE *f, const float *v, size_t n, int bits){
    int qmax = (1 << (bits - 1)) - 1;
    float scale = tensor_scale(v, n, qmax);
    fwrite(&scale, sizeof(float), 1, f);

    size_t nbytes = (n * (size_t)bits + 7) / 8;
    unsigned char *buf = safe_calloc(nbytes, 1);
    size_t pos = 0;
    for (size_t i = 0; i < n; i++){
        int q = (int)lroundf(v[i] / scale);
        if (q >  qmax) q =  qmax;
        if (q < -qmax) q = -qmax;
        //store offset by qmax so the value is never negative and fits in `bits` bits
        bits_put(buf, &pos, (unsigned int)(q + qmax), bits);
    }
    fwrite(buf, 1, nbytes, f);
    free(buf);
}

//read one tensor back out, undoing the offset and the scale
static void read_tensor(FILE *f, float *v, size_t n, int bits){
    int qmax = (1 << (bits - 1)) - 1;
    float scale;
    if (fread(&scale, sizeof(float), 1, f) != 1){
        fprintf(stderr, "quant_load: short read\n");
        exit(1);
    }
    size_t nbytes = (n * (size_t)bits + 7) / 8;
    unsigned char *buf = safe_malloc(nbytes);
    if (fread(buf, 1, nbytes, f) != nbytes){
        fprintf(stderr, "quant_load: short read\n");
        exit(1);
    }
    size_t pos = 0;
    for (size_t i = 0; i < n; i++){
        v[i] = (float)((int)bits_get(buf, &pos, bits) - qmax) * scale;
    }
    free(buf);
}

//read a tensor that was stored as plain float32
static void read_raw(FILE *f, float *v, size_t n){
    if (fread(v, sizeof(float), n, f) != n){
        fprintf(stderr, "quant_load: short read\n");
        exit(1);
    }
}

//1 if the file starts with the quantized magic
int quant_is_quantized(const char *path){
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    char id[7];
    int ok = (fread(id, 1, 7, f) == 7) && (memcmp(id, QUANT_ID, 7) == 0);
    fclose(f);
    return ok;
}

//load a quantized checkpoint into ordinary float weights
TransformerWeights *quant_load(const char *path, const TransformerConfig *cfg){
    FILE *f = fopen(path, "rb");
    if (f == NULL){ perror("fopen"); return NULL; }

    char id[7];
    int bits;
    TransformerConfig saved;
    if (fread(id, 1, 7, f) != 7 || memcmp(id, QUANT_ID, 7) != 0){
        fprintf(stderr, "quant_load: not a quantized model: %s\n", path);
        fclose(f);
        return NULL;
    }
    if (fread(&bits, sizeof(int), 1, f) != 1 || fread(&saved, sizeof(saved), 1, f) != 1){
        fprintf(stderr, "quant_load: short header\n");
        fclose(f);
        return NULL;
    }
    if (memcmp(&saved, cfg, sizeof(saved)) != 0){
        fprintf(stderr, "quant_load: config mismatch in %s\n", path);
        fclose(f);
        return NULL;
    }

    TransformerWeights *w = model_alloc(cfg);
    float **p = safe_malloc((size_t)TENSOR_COUNT(cfg) * sizeof(float *));
    size_t *n = safe_malloc((size_t)TENSOR_COUNT(cfg) * sizeof(size_t));
    int    *q = safe_malloc((size_t)TENSOR_COUNT(cfg) * sizeof(int));
    int nt = tensor_list(w, cfg, p, n, q);
    for (int t = 0; t < nt; t++){
        if (q[t]) read_tensor(f, p[t], n[t], bits);
        else      read_raw(f, p[t], n[t]);
    }

    free(p); free(n); free(q);
    fclose(f);
    return w;
}

//read the config out of a float checkpoint so we don't need the vocab file to load it
static int read_header_cfg(const char *path, TransformerConfig *cfg){
    FILE *f = fopen(path, "rb");
    if (f == NULL){ perror("fopen"); return 0; }
    char id[7];
    if (fread(id, 1, 7, f) != 7 || memcmp(id, MODEL_ID, 7) != 0){
        fprintf(stderr, "quantize: bad model ID in %s\n", path);
        fclose(f);
        return 0;
    }
    if (fread(cfg, sizeof(*cfg), 1, f) != 1){
        fprintf(stderr, "quantize: short header in %s\n", path);
        fclose(f);
        return 0;
    }
    fclose(f);
    return 1;
}

//file size in bytes, for the summary line
static long file_size(const char *path){
    FILE *f = fopen(path, "rb");
    if (f == NULL) return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

// ./slm quantize <in.bin> <out.bin> <bits>
void quantize_mode(int argc, char **argv){
    if (argc < 5){
        fprintf(stderr, "usage: %s quantize <in.bin> <out.bin> <bits 2..16>\n", argv[0]);
        return;
    }
    const char *in_path  = argv[2];
    const char *out_path = argv[3];
    int bits = atoi(argv[4]);
    if (bits < 2 || bits > 16){
        fprintf(stderr, "quantize: bits must be 2..16 (got %d)\n", bits);
        return;
    }

    //config comes from the checkpoint itself
    TransformerConfig cfg;
    if (!read_header_cfg(in_path, &cfg)) return;
    TransformerWeights *w = model_load(in_path, &cfg);
    if (w == NULL) return;

    //header: magic, bit width, config
    FILE *f = fopen(out_path, "wb");
    if (f == NULL){ perror("fopen"); model_free(w, &cfg); return; }
    fwrite(QUANT_ID, 1, 7, f);
    fwrite(&bits, sizeof(int), 1, f);
    fwrite(&cfg, sizeof(cfg), 1, f);

    float **p = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(float *));
    size_t *n = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(size_t));
    int    *q = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(int));
    int nt = tensor_list(w, &cfg, p, n, q);
    for (int t = 0; t < nt; t++){
        if (q[t]) write_tensor(f, p[t], n[t], bits);
        else      fwrite(p[t], sizeof(float), n[t], f);
    }
    fclose(f);

    //reload what we just wrote and report the worst weight it moved
    TransformerWeights *rt = quant_load(out_path, &cfg);
    float max_err = 0.0f;
    if (rt != NULL){
        float **qp = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(float *));
        size_t *qn = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(size_t));
        int    *qq = safe_malloc((size_t)TENSOR_COUNT(&cfg) * sizeof(int));
        tensor_list(rt, &cfg, qp, qn, qq);
        for (int t = 0; t < nt; t++){
            for (size_t i = 0; i < n[t]; i++){
                float e = fabsf(p[t][i] - qp[t][i]);
                if (e > max_err) max_err = e;
            }
        }
        free(qp); free(qn); free(qq);
        model_free(rt, &cfg);
    }

    long in_sz = file_size(in_path), out_sz = file_size(out_path);
    printf("quantized %s -> %s at int%d\n", in_path, out_path, bits);
    printf("  %ld -> %ld bytes (%.2fx smaller)\n", in_sz, out_sz, in_sz / (double)out_sz);
    printf("  max weight error: %.3e\n", max_err);

    free(p); free(n); free(q);
    model_free(w, &cfg);
}
