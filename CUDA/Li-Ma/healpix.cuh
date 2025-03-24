#include <cmath>
#include <stdexcept>
#include <utility>
#include <iostream>

#define PI 3.14159265358979323846

// Número de píxeles en la base HEALPix
const int N_BASE_PIXELS = 12;
#define NSIDE 64

struct coordEsf{
    double theta, phi;
};
struct coordEc{
    double ra, dec;
};

coordEsf idx_a_pos(int pix, int nside);
int pos_a_idx(coordEsf esf, int nside);
