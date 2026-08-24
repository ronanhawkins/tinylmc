#include "train/grad_check.h"
#include "train/train.h"
#include "inference/generate.h"
#include "quantization/quantize.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv){
    if (argc < 2){
        fprintf(stderr, "usage: %s <train|generate|check|quantize> [args]\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "train") == 0){
        train_mode(argc, argv);
    }
    else if (strcmp(argv[1], "generate") == 0){
        generate_mode(argc, argv);
    }
    else if (strcmp(argv[1], "check") == 0){
        gradient_check();
    }
    else if (strcmp(argv[1], "quantize") == 0){
        quantize_mode(argc, argv);
    }
    else {
        fprintf(stderr, "unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}