#include "tokenizer.h"
#include "../utils/memory.h"
#include "../../config.h"
#include "../utils/hashmap.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *word;   // ← one half of the pair
    int   count;  // ← the other half
} WordCount;

void preprocess_word(char *word){
    int write = 0;
    for (int read = 0; word[read] != '\0'; read++){
        char c = word[read];
        if (c >= 'a' && c <= 'z'){
            word[write++] = c;
        }
        else if (c >= 'A' && c <= 'Z'){
            word[write++] = c + 32;
        }
    }
    word[write] = '\0';
}

//function to update hashmap with new words from file / increase counts
static void count_file(const char *path, HashMap *counts) {
    //open file
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "could not open file: %s\n", path);
        return;
    }

    char buf[MAX_WORD_LEN];
    while (fscanf(fp, "%255s", buf) == 1) {
        preprocess_word(buf);

        //ignore empty words
        if (buf[0] == '\0') {
            continue;
        }

        //get hashmap index for new word
        int current = hashmap_get(counts, buf);
        //if previously unseen (not in hashmap) then add it
        if (current == -1) {
            hashmap_insert(counts, buf, 1);
        } 
        //reinsert with updated count
        else {
            hashmap_insert(counts, buf, current + 1);
        }
    }
    //close file
    fclose(fp);
}

//comparison function to pass to qsort
static int wordcount_cmp(const void *a, const void *b) {
    const WordCount *wa = (const WordCount *)a;
    const WordCount *wb = (const WordCount *)b;
    if (wa->count < wb->count) return 1;   /* a after b  → descending */
    if (wa->count > wb->count) return -1;  /* a before b */
    return strcmp(wa->word, wb->word);     /* tie-break alphabetically so vocab order is deterministic */
}

Vocab *vocab_build(const char *dir_path, int min_freq) {
    //create hashmap to count word frequencies
    HashMap *counts = hashmap_create(VOCAB_MAX * 8);

    //iterate through files in dataset, building the vocab
    FILE *manifest = fopen(dir_path, "r");
    if (!manifest) {
        fprintf(stderr, "could not open manifest file: %s\n", dir_path);
        exit(1);
    }
    
    char line[1024];
    while (fgets(line, sizeof(line), manifest)) {
        // strip trailing newline
        line[strcspn(line, "\n")] = '\0';
        if (line[0] == '\0') continue;
        count_file(line, counts);
    }
    fclose(manifest);

    //create array for words, contains word and count
    WordCount *words = safe_malloc((size_t)counts->size * sizeof(WordCount));
    int n_words = 0;

    //add words from hasmap to array
    for (int j = 0; j < counts->capacity; j++) {
        HashNode *node = counts->buckets[j];
        while (node != NULL) {
            //if count is more than minimum frequency then include it
            if (node->value >= min_freq) {
                //borrow pointer
                words[n_words].word  = node->key;
                words[n_words].count = node->value;
                n_words++;
            }
            node = node->next;
        }
    }

    //quicksort words
    qsort(words, (size_t)n_words, sizeof(WordCount), wordcount_cmp);

    //keep only the most frequent words, index 0 is reserved for <UNK>
    if (n_words > VOCAB_MAX - 1) n_words = VOCAB_MAX - 1;

    // allocate and populate the Vocab struct
    //n_words+1 includes <UNK>
    Vocab *v = safe_malloc(sizeof(Vocab));
    v->vocab_size  = n_words+1;
    v->unk_id      = 0;
    v->word_to_idx = hashmap_create(VOCAB_MAX * 2);
    v->idx_to_word = safe_malloc((size_t)(n_words+1) * sizeof(char *));
    v->word_freq   = safe_malloc((size_t)(n_words+1) * sizeof(int));

    //<UNK> at index -0
    v->idx_to_word[0] = safe_strdup("<UNK>");
    v->word_freq[0]   = 0;

    //populate index to word, hashmap and word count
    for (int i = 0; i < n_words; i++) {
        //i+1 used because real words start at index 1
        v->idx_to_word[i+1] = safe_strdup(words[i].word);
        v->word_freq[i+1]   = words[i].count;
        hashmap_insert(v->word_to_idx, words[i].word, i+1);
    }

    free(words);
    hashmap_free(counts);
    return v;
}

//save vocab to file
void vocab_save(const Vocab *v, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "could not open file for writing: %s\n", path);
        exit(1);
    }

    //header: vocab size
    fprintf(fp, "%d\n", v->vocab_size);

    //one line per token: index \t word
    for (int i = 0; i < v->vocab_size; i++) {
        fprintf(fp, "%d\t%s\n", i, v->idx_to_word[i]);
    }

    fclose(fp);
}

//load vocab from file
Vocab *vocab_load(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "could not open file for reading: %s\n", path);
        exit(1);
    }

    Vocab *v = safe_malloc(sizeof(Vocab));

    //read header
    if (fscanf(fp, "%d\n", &v->vocab_size) != 1) {
        fprintf(stderr, "malformed vocab file: missing header\n");
        exit(1);
    }

    v->unk_id = 0;
    v->word_to_idx = hashmap_create(VOCAB_MAX * 2);
    v->idx_to_word = safe_malloc((size_t)v->vocab_size * sizeof(char *));
    //calloc zeroes word_freq not needed anymore
    v->word_freq   = safe_calloc((size_t)v->vocab_size, sizeof(int));

    char buf[MAX_WORD_LEN];
    int idx;

    //load in data line by line
    for (int i = 0; i < v->vocab_size; i++) {
        if (fscanf(fp, "%d\t%255s\n", &idx, buf) != 2) {
            fprintf(stderr, "malformed vocab file at line %d\n", i + 1);
            exit(1);
        }

        //reject out-of-range indices
        if (idx < 0 || idx >= v->vocab_size) {
            fprintf(stderr, "malformed vocab file at line %d\n", i + 1);
            exit(1);
        }

        v->idx_to_word[idx] = safe_strdup(buf);

        //don't insert <UNK> (index 0) into the map
        if (idx != v->unk_id) {
            hashmap_insert(v->word_to_idx, buf, idx);
        }
    }

    fclose(fp);
    return v;
}

//free vocab struct
void vocab_free(Vocab *v) {
    hashmap_free(v->word_to_idx);
    for (int i = 0; i < v->vocab_size; i++) {
        free(v->idx_to_word[i]);
    }
    free(v->idx_to_word);
    free(v->word_freq);
    free(v);
}

//look up a word getting its token id
static int word_to_token(const Vocab *v, const char *word) {
    int idx = hashmap_get(v->word_to_idx, word);
    if (idx == -1) {
        return v->unk_id;
    }
    return idx;
}

//tokenize text from a file
void tokenize_file(const char *path, const Vocab *v, int **out_tokens, int *out_len) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "could not open file: %s\n", path);
        exit(1);
    }

    //resize a dynamic array as we read
    int capacity = 1024;
    int count = 0;
    int *tokens = safe_malloc((size_t)capacity * sizeof(int));

    char buf[MAX_WORD_LEN];
    while (fscanf(fp, "%255s", buf) == 1) {
        preprocess_word(buf);
        if (buf[0] == '\0') continue;

        //realloc if capacity is full
        if (count == capacity) {
            capacity *= 2;
            tokens = safe_realloc(tokens, (size_t)capacity * sizeof(int));
        }

        //insert token id into array
        tokens[count++] = word_to_token(v, buf);
    }

    //close file
    fclose(fp);

    //update output tokens arrays
    *out_tokens = tokens;
    //update output length
    *out_len    = count;
}

//tokenize text from an in-memory string
void tokenize_string(const char *text, const Vocab *v, int **out_tokens, int *out_len) {
    char *copy = safe_strdup(text);

    int capacity = 64;
    int count = 0;
    int *tokens = safe_malloc((size_t)capacity * sizeof(int));

    char *word = strtok(copy, " \t\n\r");
    while (word != NULL) {
        //preprocess_word modifies in place; word points into `copy`
        char wbuf[MAX_WORD_LEN];
        //shorten tokens to max word length
        strncpy(wbuf, word, MAX_WORD_LEN - 1);
        wbuf[MAX_WORD_LEN - 1] = '\0';

        preprocess_word(wbuf);
        if (wbuf[0] != '\0') {
            //increase capacity
            if (count == capacity) {
                capacity *= 2;
                tokens = safe_realloc(tokens, (size_t)capacity * sizeof(int));
            }
            //update token array with token
            tokens[count++] = word_to_token(v, wbuf);
        }
        
        word = strtok(NULL, " \t\n\r");
    }

    free(copy);

    //update outtokens and outlen
    *out_tokens = tokens;
    *out_len    = count;
}

//convert tokens back to a space-separated string
char *detokenize(const int *tokens, int len, const Vocab *v) {
    //compute total length needed
    //starts at 1 for null character space
    size_t total = 1;
    for (int i = 0; i < len; i++) {
        total += strlen(v->idx_to_word[tokens[i]]);
        //add room for space
        if (i > 0) total += 1;
    }

    //allocate string with correct size
    char *result = safe_malloc(total);
    result[0] = '\0';

    //concatenate tokens
    for (int i = 0; i < len; i++) {
        if (i > 0) strcat(result, " ");
        strcat(result, v->idx_to_word[tokens[i]]);
    }

    return result;
}