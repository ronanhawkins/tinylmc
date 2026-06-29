#include "random.h"
#include <stdlib.h>
#include <math.h>

//define PI
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

//function to set seed
//using function instead of srand lets us change the random number generation later
void rng_seed(unsigned int seed){
    srand(seed);
    return;
}

//returns a float in range [0,1)
float rng_uniform(void){
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

//returns a random float from a normal distribution with mean float mean and standard deviation float std
float rng_normal(float mean, float std){
    float u1, u2, z;

    //ensure u1 is not 0, avoids log(0)
    do{
        u1 = rng_uniform();
    } while(u1<=0.0f);

    u2 = rng_uniform();

    //Box-Muller transformation
    z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
    return mean + std*z;
}