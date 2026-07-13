#include "hashmap.h"
#include "memory.h"
#include <stdlib.h>
#include <string.h>

//hash function djb2
unsigned int djb2_hash(const char *str, int capacity){
    unsigned long hash = 5381;
    int c;
    while((c = *str++)){
        hash = hash * 33 + (unsigned long)c;
    }
    return (unsigned int)(hash%(unsigned long)capacity);
}

//function to create empty hashmap
HashMap* hashmap_create(int capacity){
    HashMap *map = safe_malloc(sizeof(HashMap));

    map -> buckets = safe_calloc((size_t)capacity,sizeof(HashNode *));
    map -> capacity = capacity;
    map->size = 0;
    return map;
}

//function to insert a new node into the hashmap
void hashmap_insert(HashMap *map, const char *key, int value){
    unsigned int index = djb2_hash(key,map->capacity);

    //if node exists then update value
    //go to indexed bucket
    HashNode *node = map->buckets[index];
    //check to see if any of the nodes in the bucket are the same as key
    while(node!=NULL){
        if(strcmp(node->key,key)==0){
            node->value = value;
            return;
        }
        node = node->next;
    }

    //otherwise create a new node
    HashNode *new_node = safe_malloc(sizeof(HashNode));
    new_node->key = safe_strdup(key);
    new_node->value = value;
    new_node->next = map->buckets[index];
    map->buckets[index] = new_node;
    map->size++;
    return;
}

int hashmap_get(HashMap *map, const char *key){
    unsigned int index = djb2_hash(key, map->capacity);
    
    HashNode *node = map->buckets[index];
        while (node != NULL) {
            if (strcmp(node->key, key) == 0) {
                return node->value;
            }
            node = node->next;
        }
    
        return -1; /* not found */
}

int hashmap_contains(HashMap *map, const char *key) {
    return hashmap_get(map, key) != -1;
}

void hashmap_free(HashMap *map) {
    for (int i = 0;i<map->capacity;i++){
        HashNode *node = map->buckets[i];
        while (node != NULL) {
            HashNode *next = node->next;
            free(node->key);
            free(node);
            node = next;
        }
    }
    free(map->buckets);
    free(map);
}