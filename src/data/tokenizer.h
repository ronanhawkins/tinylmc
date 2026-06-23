#include "../utils/hashmap.h"

#ifndef TOKENIZER_H
#define TOKENIZER_H

//this struct will contain mapped vocab data
typedef struct {
    //hashmap to convert word to int
    HashMap *word_to_idx;
    //map to convert int to word *char
    char **idx_to_word;
    //frequency count per word
    int *word_freq;
    //number of unique words in vocab
    int vocab_size;
    //index of <UNK> token
    int unk_id;
} Vocab;

void preprocess_word(char *word);
Vocab *vocab_build(const char *dir_path, int min_freq);
void   vocab_save(const Vocab *v, const char *path);
Vocab *vocab_load(const char *path);
void  tokenize_file(const char *path, const Vocab *v, int **out_tokens, int *out_len);
void  tokenize_string(const char *text, const Vocab *v, int **out_tokens, int *out_len);
char *detokenize(const int *tokens, int len, const Vocab *v);

/* cleanup */
void vocab_free(Vocab *v);
#endif