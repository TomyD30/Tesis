#include "simulacion.hpp"

Simulacion::Simulacion(){
    random_device rd;
    gen = mt19937(rd());
};

RayoCosmico Simulacion::RCisotropico(){
    float theta, phi; // Angulos de incidencia terrestres respecto a la pos del observatorio: theta = angulo cenital, phi = azimut
    float alpha , delta; // alpha= ascencion recta, delta= declinacion
    float E; // Energia

    float r1 , r2 , r3 , r4; //4 numeros aleatorios
    r1 = dist(gen) , r2 = dist(gen) , r3 = dist(gen) , r4 = dist(gen);
    phi = 2 * M_PI * r1; //dist uniforme en [0, 2pi]
    //eligo entre cascadas verticales o inclinadas
    if(r3 < f) theta = (sin(theta_maxV)*sin(theta_maxV)-sin(theta_minV)*sin(theta_minV))*r2 + sin(theta_minV)*sin(theta_minV);
    else theta = (sin(theta_maxI)*sin(theta_maxI)-sin(theta_minI)*sin(theta_minI))*r2 + sin(theta_minI)*sin(theta_minI);
    theta = asin(sqrt(theta));
    delta = declinacion(theta, phi);
    alpha = 2 * M_PI * r4; //dist uniforme en [0, 2pi]
    E = 0.0;
    coordEc posTierra = {alpha, delta};
    RayoCosmico RC = RayoCosmico(posTierra, E);
    return RC;
}