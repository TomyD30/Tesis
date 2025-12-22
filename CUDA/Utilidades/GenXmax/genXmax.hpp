// System Headers
#include <stdlib.h>
#include <stdio.h>
#include <sstream>
#include <fstream>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

#include <unistd.h>

#include <getopt.h>
// Random generators Libs
// #include "RandomLib/rvgs.h"       
// #include "RandomLib/rngs.h"    

#include <random>
void inicializarGenerador(unsigned long seed = std::random_device{}());

#include "fdfunciones.hpp"
#include <vector>

using namespace std;

void GenXmax(long N, double E, double A, int MODEL, int XFLAG, double *Xmaxs);