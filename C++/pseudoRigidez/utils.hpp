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

void cargarDatosAuger(string NarchivoAuger, vector<RayoCosmico> &evAuger, float Emin, bool hor = true);

void cargarFracsvsE(string Ncarpeta);
void fracsvsE(double E, float fracs[5]);
double determinarElemento(float fracs[5]);

float anguloEntreDosPuntos(coordEc, coordEc);
float ang_a_rad(float);
