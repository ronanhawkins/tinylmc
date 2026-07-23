#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    float *data;
    int rows;
    int cols;
} Matrix;

//allocation
Matrix *mat_alloc(int rows, int cols);
Matrix *mat_calloc(int rows, int cols);
void    mat_free(Matrix *m);
void    mat_copy(Matrix *dst, const Matrix *src);
Matrix *mat_clone(const Matrix *src);

//basic operations
void mat_zero(Matrix *m);
void mat_fill(Matrix *m, float val);
void mat_scale(Matrix *m, float s);
void mat_add_inplace(Matrix *a, const Matrix *b);
void mat_add(Matrix *out, const Matrix *a, const Matrix *b);
void mat_add_row_bias(Matrix *m, const float *bias);

//matrix multiply
void mat_mul(Matrix *out, const Matrix *a, const Matrix *b);
void mat_mul_abt(Matrix *out, const Matrix *a, const Matrix *b);
void mat_mul_atb(Matrix *out, const Matrix *a, const Matrix *b);
void mat_mul_atb_acc(Matrix *out, const Matrix *a, const Matrix *b);

//activation functions and layernorm
void mat_relu(Matrix *m);
void mat_relu_backward(Matrix *grad, const Matrix *pre_relu);
void mat_softmax(Matrix *m);
void mat_softmax_causal(Matrix *m);
void mat_layernorm(Matrix *out, const Matrix *x, const float *gamma, const float *beta, float *mean_buf, float *rstd_buf);
void mat_layernorm_backward(Matrix *dx, float *dgamma, float *dbeta, const Matrix *dout, const Matrix *x, const float *mean_buf, const float *rstd_buf, const float *gamma);

void mat_print(const Matrix *m, const char *name);

#endif