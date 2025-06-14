#include <cmath>
#include <stdexcept>
#include <utility>
#include <iostream>
#include "coords.hpp"

// Número de píxeles en la base HEALPix
const int N_BASE_PIXELS = 12;
#define NSIDE 64

struct Mapa{
    int npix;
    coordEsf *pixeles;
    double *valores;
};

coordEsf idx_a_pos(int pix, int nside);
int pos_a_idx(coordEsf esf, int nside);
coordEsf pix2ang(int pix, int nside);
int ang2pix(coordEsf pos, int nside);
