#include <memory.h>
#include "math/matrix.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    Matrix *a = mat_alloc(2, 2);
    Matrix *b = mat_alloc(2, 2);
    Matrix *out = mat_alloc(2, 2);
    
    float av[] = {1, 2, 3, 4};   // [[1,2],[3,4]]
    float bv[] = {5, 6, 7, 8};   // [[5,6],[7,8]]
    memcpy(a->data, av, sizeof(av));
    memcpy(b->data, bv, sizeof(bv));
    
    mat_mul(out, a, b);
    mat_print(out, "A@B");  
}