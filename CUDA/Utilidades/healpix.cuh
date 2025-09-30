#include <cmath>
#include <stdexcept>
#include <utility>
#include <iostream>
#include "coords.hpp"

#include <cuda_runtime.h>

// Número de píxeles en la base HEALPix
const int N_BASE_PIXELS = 12;
#define NSIDE 64
#define NPIX (N_BASE_PIXELS * NSIDE * NSIDE)


__host__ __device__ coordEsf idx_a_pos(int pix);
__host__ __device__ int pos_a_idx(coordEsf esf);
__host__ __device__ coordEsf pix2ang(int pix);
__host__ __device__ int ang2pix(const coordEsf &pos, bool coordCeleste);

__host__ __device__ coordEsf* obtenerPixeles();

