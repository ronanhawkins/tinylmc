#ifndef GRAD_CHECK_H
#define GRAD_CHECK_H
#include "../math/matrix.h"

//everything layernorm needs
typedef struct {
    //layernorm input matrix
    Matrix *x;
    //layernorm output matrix
    Matrix *y;
    //fixed random matrix, doubles as dout
    Matrix *W;
    float  *gamma;
    float  *beta;
    float  *mean_buf;
    float  *rstd_buf;
} LNContext;

void gradient_check(void);

#endif