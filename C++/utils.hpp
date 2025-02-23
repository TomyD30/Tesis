#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>

#define M_PI 3.14159265358979323846

using namespace std;

struct coordEc{
    float ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};
float ang_a_rad(float);
struct RayoCosmico{
    coordEc posTierra;
    float E;
    RayoCosmico(coordEc, float);
};

float anguloEntreDosPuntos(coordEc, coordEc);
int angBin(float);

const float latitudPierreAuger = -35.2/180.0*M_PI;
// Funcion que calcula la declinacion dados los angulos de incidencia respecto al observatorio
float declinacion(float theta, float phi);

void sumarCumulativo(int*,int,int);

double binomialProbabilityGreaterThan(int n, int x, double p);