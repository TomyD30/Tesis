#include "utils.hpp"

RayoCosmico::RayoCosmico(coordEc p, float E){
    posTierra = p;
    E = E;
}

float anguloEntreDosPuntos(coordEc p1, coordEc p2){
    float cos_d = sin(p1.dec) * sin(p2.dec) + cos(p1.dec) * cos(p2.dec) * cos(p1.ra - p2.ra);
    if(cos_d > 1) cos_d = 1;
    else if(cos_d < -1) cos_d = -1;
    float d = acos(cos_d);

    return d;
}

int angBin(float d){ //ver de hacer mas general
    if(d<1) return 0;
    else if(d < 5) return (int)(d*4)-3; 
    else return (int)d+12;
}

float declinacion(float theta, float phi){
    // float sen_delta = sin(theta) * sin(latitudPierreAuger) + cos(theta) * cos(latitudPierreAuger) * cos(phi);
    float sen_delta = cos(theta) * sin(latitudPierreAuger) + sin(theta) * cos(latitudPierreAuger) * sin(phi);
    if(sen_delta > 1) sen_delta = 1;
    if(sen_delta < -1) sen_delta = -1;
    //cual de las dos esta bien? tener en cuenta que para theta=0, declinacion=latitud
    return asin(sen_delta);
}

// Función para calcular el coeficiente binomial
int binomialCoefficient(int n, int k) {
    if (k > n) return 0;
    if (k == 0 || k == n) return 1;
    int res = 1;
    for (int i = 1; i <= k; ++i) {
        res *= (n - i + 1);
        res /= i;
    }
    return res;
}

// Función para calcular la probabilidad binomial
double binomialProbability(int n, int k, double p) {
    int coeff = binomialCoefficient(n, k);
    return coeff * pow(p, k) * pow(1 - p, n - k);
}

// Función para calcular la probabilidad de obtener más de x éxitos
double binomialProbabilityGreaterThan(int n, int x, double p) {
    double prob = 0.0;
    for (int k = x + 1; k <= n; ++k) {
        prob += binomialProbability(n, k, p);
    }
    return prob;
}