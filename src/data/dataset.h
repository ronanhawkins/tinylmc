#ifndef DATASET_H
#define DATASET_H

#include "tokenizer.h"

typedef struct {
    //array of all token ids
    int *tokens;
    //total number of tokens
    int  length;
} Dataset;

Dataset *dataset_build(const char *dir_path, const Vocab *v);
void dataset_free(Dataset *d);

void get_batch(const Dataset *d, int *inputs, int *targets, int batch_size, int seq_len);

#endif