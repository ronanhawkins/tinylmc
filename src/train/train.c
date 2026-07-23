#include "train.h"
#include "../model/model.h"
#include "backward.h"
#include "loss.h"
#include "optimizer.h"
#include "../data/dataset.h"
#include "../data/tokenizer.h"
#include "../utils/memory.h"
#include "../../config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

//verify file exists
static int file_exists(const char *path){
    FILE *f = fopen(path, "rb");
    if (f){ fclose(f); return 1; }
    return 0;
}

//one optimization step over a full batch already sitting in inputs/targets.
//returns mean loss over the batch.
//grads accumulate across items, so zero ONCE here before the item loop
static float train_step(TransformerWeights *w, TransformerGrads *grads, TransformerActivations *acts, ForwardScratch *fs, BackwardScratch *bs, AdamState *adam, const int *inputs, const int *targets, Matrix *grad_logits, const TransformerConfig *cfg){
    model_grads_zero(grads, cfg);
    float total_loss = 0.0f;

    for (int i = 0; i < BATCH_SIZE; i++){
        const int *in_i  = inputs  + (size_t)i * SEQ_LEN;
        const int *tgt_i = targets + (size_t)i * SEQ_LEN;

        model_forward(acts, in_i, SEQ_LEN, w, cfg, fs);
        float loss;
        cross_entropy_loss(&loss, grad_logits, acts->logits, tgt_i, SEQ_LEN);
        total_loss += loss;

        //fold the 1/BATCH_SIZE batch-mean into the seed. backward is linear in
        //grad_logits, so accumulating these scaled seeds == scaling the summed grads once.
        mat_scale(grad_logits, 1.0f / (float)BATCH_SIZE);
        model_backward(grads, acts, in_i, SEQ_LEN, w, cfg, bs, grad_logits);
    }

    adam_step(w, grads, adam, cfg, LEARNING_RATE);
    return total_loss / (float)BATCH_SIZE;
}

void train_mode(int argc, char **argv){
    //defaults
    const char *data_path = MANIFEST_PATH;
    const char *vocab_path = "vocab.txt";
    const char *ckpt_path = "model.bin";
    int epochs  = 1;
    int overfit = 0;

    //OpenMP Notifications
    #ifdef _OPENMP
        printf("OpenMP enabled, max threads: %d\n", omp_get_max_threads());
    #else
        printf("OpenMP NOT enabled (pragmas are no-ops)\n");
    #endif
    
    //parse args (skip argv[0]=prog, argv[1]="train")
    for (int i = 2; i < argc; i++){
        if      (strcmp(argv[i], "--data")       == 0 && i + 1 < argc) data_path  = argv[++i];
        else if (strcmp(argv[i], "--vocab")      == 0 && i + 1 < argc) vocab_path = argv[++i];
        else if (strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) ckpt_path  = argv[++i];
        else if (strcmp(argv[i], "--epochs")     == 0 && i + 1 < argc) epochs     = atoi(argv[++i]);
        else if (strcmp(argv[i], "--overfit")    == 0)                 overfit    = 1;
        else fprintf(stderr, "train: ignoring unknown arg '%s'\n", argv[i]);
    }

    //vocab: load if present, else build from data and save
    Vocab *vocab;
    if (file_exists(vocab_path)){
        printf("loading vocab from %s\n", vocab_path);
        vocab = vocab_load(vocab_path);
    } else {
        printf("building vocab from %s\n", data_path);
        vocab = vocab_build(data_path, MIN_WORD_FREQ);
        vocab_save(vocab, vocab_path);
        printf("built and saved vocab (%d tokens) to %s\n", vocab->vocab_size, vocab_path);
    }

    //config: vocab_size comes from the ACTUAL vocab, not VOCAB_MAX, the embedding
    //and unembedding tables must be sized to the real token count.
    TransformerConfig cfg = model_config_default();
    cfg.vocab_size = vocab->vocab_size;

    //dataset
    printf("building dataset from %s\n", data_path);
    Dataset *data = dataset_build(data_path, vocab);
    printf("dataset: %d tokens\n", data->length);

    //weights: load checkpoint if present, else init fresh
    TransformerWeights *w;
    if (file_exists(ckpt_path)){
        printf("loading weights from %s\n", ckpt_path);
        w = model_load(ckpt_path, &cfg);
    } else {
        printf("initializing fresh weights\n");
        w = model_alloc(&cfg);
        model_init_weights(w, &cfg);
    }

    //optimizer + workspaces (allocate once, reuse every step)
    AdamState *adam = adam_init(&cfg);
    TransformerGrads *grads = model_alloc(&cfg);
    TransformerActivations *acts = model_acts_alloc(&cfg);
    ForwardScratch *fs = scratch_alloc(&cfg);
    BackwardScratch *bs = backward_scratch_alloc(&cfg);

    //batch buffers + grad_logits, reused across steps and items
    int *inputs  = safe_malloc((size_t)BATCH_SIZE * SEQ_LEN * sizeof(int));
    int *targets = safe_malloc((size_t)BATCH_SIZE * SEQ_LEN * sizeof(int));
    Matrix *grad_logits = mat_alloc(SEQ_LEN, cfg.vocab_size);

    if (overfit){
        //one fixed batch, trained repeatedly, loss should fall toward ~0.
        //epochs is reinterpreted as the step count here (default 1000).
        int steps = (epochs > 1) ? epochs : 1000;
        printf("overfit mode: one batch, %d steps (watch loss fall)\n", steps);

        get_batch(data, inputs, targets, BATCH_SIZE, SEQ_LEN);
        for (int step = 0; step < steps; step++){
            float loss = train_step(w, grads, acts, fs, bs, adam, inputs, targets, grad_logits, &cfg);
            if (step % 10 == 0) printf("step %4d  loss %.4f\n", step, loss);
        }
        model_save(w, &cfg, ckpt_path);
        printf("final checkpoint saved to %s\n", ckpt_path);
    } 
    else {
        int steps_per_epoch = data->length / (BATCH_SIZE * SEQ_LEN);
        if (steps_per_epoch < 1) steps_per_epoch = 1;
        printf("training: %d epoch(s), %d steps each\n", epochs, steps_per_epoch);

        int global_step = 0;
        for (int epoch = 0; epoch < epochs; epoch++){
            for (int step = 0; step < steps_per_epoch; step++){
                get_batch(data, inputs, targets, BATCH_SIZE, SEQ_LEN);
                float loss = train_step(w, grads, acts, fs, bs, adam, inputs, targets, grad_logits, &cfg);

                if (global_step % 10 == 0)
                    printf("epoch %d  step %d  loss %.4f\n", epoch, step, loss);
                if (global_step > 0 && global_step % 500 == 0){
                    model_save(w, &cfg, ckpt_path);
                    printf("  checkpoint saved to %s (step %d)\n", ckpt_path, global_step);
                }
                global_step++;
            }
        }
        model_save(w, &cfg, ckpt_path);
        printf("final checkpoint saved to %s\n", ckpt_path);
    }

    //cleanup
    mat_free(grad_logits);
    free(inputs);
    free(targets);
    backward_scratch_free(bs);
    scratch_free(fs);
    model_acts_free(acts, &cfg);
    model_free(grads, &cfg);
    adam_free(adam, &cfg);
    model_free(w, &cfg);
    dataset_free(data);
    vocab_free(vocab);
}