#ifndef QUANTIZE_H
#define QUANTIZE_H

#include "../model/model.h"

// "./slm quantize <in.bin> <out.bin> <bits>"  (bits 2..16)
void quantize_mode(int argc, char **argv);

// 1 if the file is a quantized checkpoint rather than a plain float one
int quant_is_quantized(const char *path);

// load a quantized checkpoint, dequantised back into normal float weights
TransformerWeights *quant_load(const char *path, const TransformerConfig *cfg);

#endif
