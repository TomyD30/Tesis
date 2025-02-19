/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.chh"

#include <cmath>

coordEc randEc(){
    coordEc p;
    p.alpha = 2 * M_PI * rand() / RAND_MAX;
    p.delta = M_PI * rand() / RAND_MAX - M_PI / 2;
    return p;
}

float anguloEntreDosPuntos(coordEc p1, coordEc p2){
    float cos_d = sin(p1.delta) * sin(p2.delta) + cos(p1.delta) * cos(p2.delta) * cos(p1.alpha - p2.alpha);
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

// (Por ahora) Solo Cen A
void Analisis::targetedPValue(){
    // Coordenadas del objeto a estudiar
    float alphaObj = 0.0, deltaObj = 0.0;
    coordEc obj{alphaObj, deltaObj};

    int *nEvents = new int[EBINS*ANGBINS]();

    for(int n = 0; n < nSim; n++){
        for(int i = 0; i < EBINS; i++){
            float Eth = EBusq[i];
            for(int j = 0; j < nEvxE[i]; j++){
                coordEc rcSim = randEc();
                float d = anguloEntreDosPuntos(obj, rcSim)*180/M_PI;
                //! aca va algo que tengo que ver
                int angbin = angBin(d);
                nEvents[i*ANGBINS + angbin]++;
            }
        }
    }
}