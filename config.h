#ifndef CONFIG_H
#define CONFIG_H

//unique model identifier (used for model lerification when saving/loading)
// 7 bytes
#define MODEL_ID "TNS0.1"

// Tokenizer/data
#define VOCAB_MAX     4096
#define MAX_WORD_LEN  256
#define MIN_WORD_FREQ 2
#define MANIFEST_PATH "data/files.txt"

// Model architecture
#define D_MODEL       64
#define D_FF          256
#define N_HEADS       4
#define D_HEAD        16
#define N_LAYERS      2
#define SEQ_LEN       64
#define VOCAB_MAX     4096

// Training
#define BATCH_SIZE    14
#define LEARNING_RATE 3e-4f
#define ADAM_B1       0.9f
#define ADAM_B2       0.999f
#define ADAM_EPS      1e-8f

// OpenMP tuning: a loop only runs multithreaded when its total work exceeds
// these thresholds; below them thread dispatch costs more than it saves.
#define OMP_MATMUL_MIN_WORK  (1L << 21)  // multiply-accumulates per matmul
#define OMP_ELEMENT_MIN_WORK (1L << 14)  // elements per row-wise/element-wise loop

#endif