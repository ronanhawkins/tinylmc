#ifndef HASHMAP_H
#define HASHMAP_H

typedef struct HashNode{
    char *key;
    int value;
    struct HashNode *next;
} HashNode;

typedef struct{
    HashNode **buckets;
    int capacity;
    int size;
} HashMap;

unsigned int djb2_hash(const char *str, int capacity);

HashMap *hashmap_create(int capacity);
void hashmap_insert(HashMap *map, const char *key, int value);
int  hashmap_get(HashMap *map, const char *key);
int  hashmap_contains(HashMap *map, const char *key);
void hashmap_free(HashMap *map);

#endif