#include "matrix.h"
#include <assert.h>
#include "../utils/memory.h"
#include "../../config.h"  // IWYU pragma: keep
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_in_parallel() 0
#endif

//allocate memory for new matrix
Matrix *mat_alloc(int rows, int cols){
    Matrix *mat = safe_malloc(sizeof(Matrix));
    mat->data = safe_malloc((size_t)rows*cols*sizeof(float));
    mat->cols = cols;
    mat->rows = rows;
    return mat;
}

//calloc memory for new matrix
Matrix *mat_calloc(int rows, int cols){
    Matrix *mat = safe_malloc(sizeof(Matrix));
    mat->data = safe_calloc((size_t)rows*cols, sizeof(float));
    mat->cols = cols;
    mat->rows = rows;
    return mat;
}

//free memory of matrix
void mat_free(Matrix *mat){
    free(mat->data);
    free(mat);
}

//copy matrix data from src to dst
//assumes dst has the same dimensions as src
void mat_copy(Matrix *dst, const Matrix *src){
    //assert dimensions are equal
    assert(dst->rows == src->rows && dst->cols == src->cols);
    memcpy(dst->data,src->data,(size_t)src->rows*src->cols*sizeof(float));
}

//clone to new matrix
Matrix *mat_clone(const Matrix *src){
    Matrix *dst = mat_alloc(src->rows,src->cols);
    mat_copy(dst,src);
    return dst;
}

//set all matrix values to 0
void mat_zero(Matrix *m){
    size_t n = (size_t)m->rows * m->cols;
    for (size_t i = 0; i < n; i++){
        m->data[i] = 0.0f;
    }
}

//set all matrix values to val
void mat_fill(Matrix *m, float val){
    size_t n = (size_t)m->rows * m->cols;
    for (size_t i = 0; i < n; i++){
        m->data[i] = val;
    }
}

//multiply all values in matrix by s
void mat_scale(Matrix *m, float s){
    size_t n = (size_t)m->rows * m->cols;
    for (size_t i = 0; i < n; i++){
        m->data[i] *= s;
    }
}

//add matrices together, inplace with output at a
void mat_add_inplace(Matrix *a, const Matrix *b){
    assert(a->rows == b->rows && a->cols == b->cols);
    size_t n = (size_t)a->rows * a->cols;
    for (size_t i = 0; i < n; i++){
        a->data[i] += b->data[i];
    }
}

//add matrices together to an output array
void mat_add(Matrix *out, const Matrix *a, const Matrix *b){
    assert(a->rows == b->rows && a->cols == b->cols && out->rows == a->rows && out->cols == a->cols);
    size_t n = (size_t)a->rows * a->cols;
    for (size_t i = 0; i < n; i++){
        out->data[i] = a->data[i] + b->data[i];
    }
}

//add a bias vector of length m->cols to every row
void mat_add_row_bias(Matrix *m, const float *bias){
    for (int i = 0; i<m->rows;i++){
        for (int j = 0; j < m->cols; j++){
            m->data[i * m->cols + j] += bias[j];
        }
    }
}

//matrix multiplication
//i-k-j order: for each row of a, stream rows of b sequentially and accumulate
//into the output row. every access in the inner loop is contiguous, so the
//compiler can vectorize it (the old i-j-k order walked b by columns)
void mat_mul(Matrix *out, const Matrix *a, const Matrix *b){
    //ensure compatable dimensions
    assert(a->cols == b->rows);
    assert(out->rows == a->rows && out->cols == b->cols);

    int m = a->rows;
    int k = a->cols;
    //a->cols == b->rows
    int n = b->cols;

    //iterate through rows of a. rows are independent, so each thread owns
    //whole output rows
    #pragma omp parallel for if(!omp_in_parallel() && (long)m*k*n >= OMP_MATMUL_MIN_WORK)
    for (int i = 0; i < m; i++){
        float *orow = out->data + i * n;
        const float *arow = a->data + i * k;
        for (int j = 0; j < n; j++){
            orow[j] = 0.0f;
        }
        //broadcast a[i][p] against the whole (contiguous) row p of b
        for (int p = 0; p < k; p++){
            float a_ip = arow[p];
            const float *brow = b->data + p * n;
            for (int j = 0; j < n; j++){
                orow[j] += a_ip * brow[j];
            }
        }
    }
}

//multiply matrix a by the transpose of matrix b
void mat_mul_abt(Matrix *out, const Matrix *a, const Matrix *b){
    //ensure correct dimensions
    assert(a->cols == b->cols);
    assert(out->rows == a->rows && out->cols == b->rows);
    
    int m = a->rows;
    int k = a->cols;
    //a->cols == b->cols
    int n = b->rows;

    //output rows are independent (each is a fresh dot-product pass)
    #pragma omp parallel for if(!omp_in_parallel() && (long)m*k*n >= OMP_MATMUL_MIN_WORK)
    for (int i = 0; i < m; i++){
        for (int j = 0; j < n; j++){
            float sum = 0.0f;
            for (int p = 0; p < k; p++){
                //sum += a[i][p] * b[j][p]
                sum += a->data[i * k + p] * b->data[j * k + p];
            }
            out->data[i * n + j] = sum;
        }
    }
}

//multiply the transpose of matrix a by matrix b
void mat_mul_atb(Matrix *out, const Matrix *a, const Matrix *b){
    //assert correct dimensions
    assert(a->rows == b->rows);
    assert(out->rows == a->cols && out->cols == b->cols);
    int m = a->cols;
    int k = a->rows;
    //a->rows==b->rows
    int n = b->cols;
    //row-per-thread layout: each thread owns whole output rows and walks p
    #pragma omp parallel for if(!omp_in_parallel() && (long)m*k*n >= OMP_MATMUL_MIN_WORK)
    for (int i = 0; i < m; i++){
        float *orow = out->data + i * n;
        for (int j = 0; j < n; j++){
            orow[j] = 0.0f;
        }
        //out[i][j] += a[p][i] * b[p][j]
        for (int p = 0; p < k; p++){
            float a_pi = a->data[p * m + i];
            const float *brow = b->data + p * n;
            for (int j = 0; j < n; j++){
                orow[j] += a_pi * brow[j];
            }
        }
    }
}

//alternative transpose multiplication that accumulates at the destination instead of =
void mat_mul_atb_acc(Matrix *out, const Matrix *a, const Matrix *b){
    //assert correct dimensions
    assert(a->rows == b->rows);
    assert(out->rows == a->cols && out->cols == b->cols);
    int m = a->cols;
    int k = a->rows;
    //a->rows==b->rows
    int n = b->cols;
    //same row-per-thread layout as mat_mul_atb, but accumulating into
    //existing out rows instead of zero-initializing them
    #pragma omp parallel for if(!omp_in_parallel() && (long)m*k*n >= OMP_MATMUL_MIN_WORK)
    for (int i = 0; i < m; i++){
        float *orow = out->data + i * n;
        //out[i][j] += a[p][i] * b[p][j]
        for (int p = 0; p < k; p++){
            float a_pi = a->data[p * m + i];
            const float *brow = b->data + p * n;
            for (int j = 0; j < n; j++){
                orow[j] += a_pi * brow[j];
            }
        }
    }
}

//relu activation function
void mat_relu(Matrix *m){
    size_t n = (size_t)m->rows * m->cols;
    for (size_t i = 0; i < n; i++){
        m->data[i] = fmaxf(m->data[i], 0.0f);
    }
}

//backwards relu function
//used for the backwards pass
//zeroes gradient entries where the pre-relu input was <= 0
void mat_relu_backward(Matrix *grad, const Matrix *pre_relu){
    assert(grad->rows == pre_relu->rows && grad->cols == pre_relu->cols);
    size_t n = (size_t)grad->rows * grad->cols;
    for (size_t i = 0; i < n; i++){
        if (pre_relu->data[i] <= 0.0f){
            grad->data[i] = 0.0f;
        }
    }
}

//softmax activation function
//row-wise softmax, each row becomes a probability distribution summing to 1
void mat_softmax(Matrix *m){
    //rows are independent probability distributions
    #pragma omp parallel for if(!omp_in_parallel() && (long)m->rows*m->cols >= OMP_ELEMENT_MIN_WORK)
    for (int i = 0; i < m->rows; i++){
        //pointer to the start of row i
        float *row = m->data + i * m->cols;

        //find row max
        float max = row[0];
        for (int j = 1; j < m->cols; j++){
            if (row[j] > max) max = row[j];
        }

        //sum e^j-max for each element j in the row
        float sum = 0.0f;
        for (int j = 0; j < m->cols; j++){
            row[j] = expf(row[j] - max);
            sum += row[j];
        }

        //divide each in the rowelement by the sum
        for (int j = 0; j < m->cols; j++){
            row[j] /= sum;
        }
    }
}

//causal row-wise softmax: row i is normalized over its first i+1 entries only,
//entries above the diagonal are set to 0. used for masked attention scores
//the masked triangle never gets an expf call (it would softmax to 0 anyway)
void mat_softmax_causal(Matrix *m){
    //rows are independent probability distributions
    #pragma omp parallel for if(!omp_in_parallel() && (long)m->rows*m->cols >= OMP_ELEMENT_MIN_WORK)
    for (int i = 0; i < m->rows; i++){
        float *row = m->data + i * m->cols;
        //positions 0..i may attend
        int keep = i + 1;

        //find max over the keep-region
        float max = row[0];
        for (int j = 1; j < keep; j++){
            if (row[j] > max) max = row[j];
        }

        //exp + sum over the keep-region
        float sum = 0.0f;
        for (int j = 0; j < keep; j++){
            row[j] = expf(row[j] - max);
            sum += row[j];
        }

        //normalize the keep-region, zero the masked tail
        float inv_sum = 1.0f / sum;
        for (int j = 0; j < keep; j++){
            row[j] *= inv_sum;
        }
        for (int j = keep; j < m->cols; j++){
            row[j] = 0.0f;
        }
    }
}

//layernorm normalizes each row to have mean of 0 and stddev of 1, then applying a learned scale and shift (gamma,beta)
void mat_layernorm(Matrix *out, const Matrix *x, const float *gamma, const float *beta, float *mean_buf, float *rstd_buf){
    assert(out->rows == x->rows && out->cols == x->cols);

    int cols = x->cols;
    const float eps = 1e-5f;

    //iterate through rows
    #pragma omp parallel for if(!omp_in_parallel() && (long)x->rows*cols >= OMP_ELEMENT_MIN_WORK)
    for (int i = 0; i < x->rows; i++){
        const float *xrow = x->data + i * cols;
        float *outrow = out->data + i * cols;

        //calculate mean for row
        float mean = 0.0f;
        for (int j = 0; j < cols; j++){
            mean += xrow[j];
        }
        mean /= (float)cols;

        //get variance of row and then calculate reciprocal stddev
        float var = 0.0f;
        for (int j = 0; j < cols; j++){
            float diff = xrow[j] - mean;
            var += diff * diff;
        }
        var /= (float)cols;
        float rstd = 1.0f / sqrtf(var + eps);

        //normalize ((element - mean) * rstd) and then scale by gamma and shift by beta
        for (int j = 0; j < cols; j++){
            float norm = (xrow[j] - mean) * rstd;
            outrow[j] = norm * gamma[j] + beta[j];
        }
        
        //cache mean and rstd to variables for use in backward pass
        mean_buf[i] = mean;
        rstd_buf[i] = rstd;
    }
}

//backwards pass for layernorm
void mat_layernorm_backward(Matrix *dx, float *dgamma, float *dbeta, const Matrix *dout, const Matrix *x, const float *mean_buf, const float *rstd_buf, const float *gamma){
    assert(dx->rows == x->rows && dx->cols == x->cols);
    assert(dout->rows == x->rows && dout->cols == x->cols);

    int cols = x->cols;
    float inv_D = 1.0f / (float)cols;

    //proceed one row at a time
    for (int i = 0; i < x->rows; i++){
        //create pointers to rows, allows indexing (xrow[j] instead of x->data[i*cols + j])
        const float *xrow = x->data + i * cols;
        const float *drow = dout->data + i * cols;
        float *dxrow = dx->data + i * cols;

        //cached forward stats for this row
        float mean = mean_buf[i];
        float rstd = rstd_buf[i];

        //first pass accumulate gamma/beta grads and 2 row reductions
        float s1 = 0.0f;
        float s2 = 0.0f;
        for(int j = 0; j < cols; j++){
            float xhat = (xrow[j] - mean) * rstd;
            float dxhat = drow[j] * gamma[j];

            //shared across all rows, so accumulate
            dbeta[j]  += drow[j];
            dgamma[j] += drow[j] * xhat;
            
            s1 += dxhat;
            s2 += dxhat * xhat;
        }

        //second pass three-term input gradient
        for (int j = 0; j < cols; j++){
            float xhat  = (xrow[j] - mean) * rstd;
            float dxhat = drow[j] * gamma[j];
            dxrow[j] = rstd * (dxhat - s1 * inv_D - xhat * s2 * inv_D);
        }
    }
}

//print a matrix
void mat_print(const Matrix *m, const char *name){
    printf("%s:\n", name);
    for (int i = 0; i < m->rows; i++){
        for (int j = 0; j < m->cols; j++){
            printf("%f ", m->data[i * m->cols + j]);
        }
        printf("\n");
    }
}
