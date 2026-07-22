#include <memory.h>
#include "train/grad_check.h"
#include "train/train.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv){
    if (argc < 2){
        fprintf(stderr, "usage: %s <train|check> [args]\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "train") == 0){
        train_mode(argc, argv);
    } 
    else if (strcmp(argv[1], "check") == 0){
        gradient_check();
    } 
    else {
        fprintf(stderr, "unknown mode: %s\n", argv[1]);
        return 1;
    }
    return 0;
}