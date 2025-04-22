#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

using namespace std;

void cargarEnergiasAuger(string NarchivoAuger, int &nAuger, double *&energias, float Emin);

void cargarFracsvsE(string Ncarpeta);
void fracsvsE(double E, float fracs[5]);
double determinarElemento(float fracs[5]);
