#ifndef RANDOM_H
#define RANDOM_H

void rng_seed(unsigned int seed);
float rng_uniform(void);
float rng_normal(float mean, float std);

#endif