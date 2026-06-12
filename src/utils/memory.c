#include "memory.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

//function to malloc, ensure it completes
void *safe_malloc(size_t size){
    void *p = malloc(size);
    if(!p){
        fprintf(stderr,"malloc failed: requested %zu bytes\n",size);
        exit(1);
    }
    return p;
}

//function to calloc, ensure it completes
void *safe_calloc(size_t count, size_t size){
    void *p = calloc(count,size);
    if(!p){
        fprintf(stderr,"calloc failed: requested %zu x %zu bytes\n",count,size);
        exit(1);
    }
    return p;
}

//function to realloc, ensure it completes
void *safe_realloc(void *ptr,size_t size){
    void *p = realloc(ptr,size);
    if(!p){
        fprintf(stderr,"realloc failed: requested %zu bytes",size);
        exit(1);
    }
    return p;
}

//function to duplicate string
char *safe_strdup(const char *s){
    size_t len = strlen(s)+1;
    char *copy = safe_malloc(len);
    memcpy(copy,s,len);
    return copy;
}