#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>

using namespace std;

#define M_PI 3.14159265358979323846

struct coordEc{
    float ra , dec; //alpha: ascencion recta , delta: declinacion EN RADIANES!
};
struct RayoCosmico{
    coordEc posTierra;
    float E;
    float th;
    RayoCosmico(coordEc, float, float);
};

struct RayoCosmicoXmax{
    coordEc posTierra;
    float E;
    float th;
    double Xmax;
    RayoCosmicoXmax(coordEc, float, float, double);
};

void cargarDatosAuger(string NarchivoAuger, vector<RayoCosmico> &evAuger, float Emin, bool hor = true);
void cargarDatosAugerconXmax(string NarchivoAuger, vector<RayoCosmicoXmax> &evAuger, float Emin, bool hor);

struct fracs_E{
    vector<vector<float>> energiasElem;
    vector<vector<float>> fracsElem;
};
struct fracs_E_2{
    vector<float> energias;
    vector<vector<float>> fracsElem;
};

fracs_E cargarFracsvsE(string Ncarpeta);    
fracs_E_2 cargarFracsvsE_2(string Narchivo);
void fracsvsE(double E, float fracs[5], fracs_E datos);
void fracsvsE_2(double E, float fracs[5], fracs_E_2 datos);
double determinarElemento(float fracs[5]);

float anguloEntreDosPuntos(coordEc, coordEc);
float ang_a_rad(float);
