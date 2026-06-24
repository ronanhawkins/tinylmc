#include "dataset.h"
#include "tokenizer.h"
#include "../utils/memory.h"
#include "../utils/random.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

//build dataset by tokenizing every file into one array
Dataset *dataset_build(const char *dir_path, const Vocab *v) {
    Dataset *d = safe_malloc(sizeof(Dataset));

    //dynamic array
    int capacity = 1 << 20;   //start at about 1 million tokens
    int length = 0;
    int *tokens = safe_malloc((size_t)capacity * sizeof(int));

    //iterate the manifest
    FILE *manifest = fopen(dir_path, "r");
    if (!manifest) {
        fprintf(stderr, "could not open manifest file: %s\n", dir_path);
        exit(1);
    }

    char line[1024];
    while (fgets(line, sizeof(line), manifest)) {
        line[strcspn(line, "\n")] = '\0';
        if (line[0] == '\0') continue;

        //tokenize file
        int *file_tokens;
        int  file_len;
        tokenize_file(line, v, &file_tokens, &file_len);

        //realloc if file is too large
        if (length + file_len > capacity) {
            while (length + file_len > capacity) {
                capacity *= 2;
            }
            tokens = safe_realloc(tokens, (size_t)capacity * sizeof(int));
        }

        //append this file tokens onto the end
        memcpy(tokens + length, file_tokens, (size_t)file_len * sizeof(int));
        length += file_len;

        free(file_tokens);
    }
    fclose(manifest);

    d->tokens = tokens;
    d->length = length;
    return d;
}

//free dataset
void dataset_free(Dataset *d) {
    free(d->tokens);
    free(d);
}

//fill caller-provided inputs/targets buffers with one random batch
void get_batch(const Dataset *d, int *inputs, int *targets, int batch_size, int seq_len) {
    //ensure seq_len is not longer than dataset length, very rare case
    assert(d->length > seq_len + 1);
    //largest valid start position, seq_len inputs and final target
    int max_start = d->length - seq_len - 1;

    for (int b = 0; b < batch_size; b++) {
        //random start in [0, max_start]
        int start = (int)(rng_uniform() * (float)(max_start + 1));

        if (start > max_start) start = max_start;

        //copy seq_len tokens for inputs, and shifted by 1 for targets
        for (int t = 0; t < seq_len; t++) {
            inputs[b * seq_len + t]  = d->tokens[start + t];
            targets[b * seq_len + t] = d->tokens[start + t + 1];
        }
    }
}