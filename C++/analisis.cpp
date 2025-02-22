/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.hpp"

void Analisis::cargarDatosAuger(string NarchivoAuger , float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float E, ra, dec;
    float Eth = EBusq[EBINS-1];
    int i = 1;
    while(archivoAuger >> ra >> dec >> E){
        if(E < Emin) break;
        if(E < Eth) nEvxE[(int)(Eth-Emin)] = nAuger , i++, Eth = EBusq[EBINS-i]; //cuento cuantos eventos hay en cada energia
        nAuger++;
        evAuger.push_back({{ra, dec}, E});
    }
    nEvxE[0] = nAuger;
    archivoAuger.close();
}

void Analisis::separarEventos(coordEc obj, int* nEvxEyA){
    for(int i = 0; i < nAuger; i++){
        float d = anguloEntreDosPuntos(obj, evAuger[i].posTierra)*180/M_PI;
        int angbin = angBin(d);
        int idx = (int)(evAuger[i].E - EBusq[0]) + angbin;
        if(angbin < ANGBINS) nEvxEyA[idx]++;
    }
}

Analisis::Analisis(int nSim){
    this->nSim = nSim;
    nAuger = 0;
    for(int i = 0; i < EBINS; i++) nEvxE[i] = 0;
    simulacion = Simulacion();
}

// (Por ahora) Solo Cen A
void Analisis::targetedPValue(){
    // Coordenadas del objeto a estudiar
    float alphaObj = 201.4, deltaObj = -43.0;
    coordEc obj{alphaObj, deltaObj};

    //! Falta
    int *nEvAuger = new int[EBINS*ANGBINS](); //guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, nEvAuger);

    float prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados asumiendo una dist isotropica, por cada bin de energia y angulo

    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    //OJO: deberia chequear que no se pase del limite del int maximo
    int nEvSim[EBINS*ANGBINS]; //guarda el numero de eventos simulados por cada bin de energia y angulo

    //Loop sobre el numero de simulaciones isotropicas
    for(int n = 0; n < nSim; n++){
        for(int e = 0; e < EBINS; e++){
            float Eth = EBusq[e];
            for(int i = 0; i < nEvxE[e]; i++){
                RayoCosmico rcSim = simulacion.RCisotropico();
                float d = anguloEntreDosPuntos(obj, rcSim.posTierra)*180/M_PI;
                int angbin = angBin(d);
                if(angbin < ANGBINS) nEvSim[e*ANGBINS + angbin]++; //primero solo sumo en el bin limite y despues sumo lo que falta
            }
        }
        //creo que no hace falta hacer nada mas dentro de este loop, solo hago simulaciones para calcular la probabilidad esperada
    }

    // sumo lo que falta (cumulativo)
    for(int e = EBINS-1 ; e >= 0 ; e--){
        for(int a = 0 ; a < ANGBINS ; a++){
            if(a > 0) nEvSim[e*ANGBINS + a] += nEvSim[e*ANGBINS + (a-1)]; //sumo el angulo anterior
            if(e < EBINS-1) nEvSim[e*ANGBINS + a] += nEvSim[(e+1)*ANGBINS + a]; //sumo el threshold superior
            if(a > 0 && e < EBINS-1) nEvSim[e*ANGBINS + a] -= nEvSim[(e+1)*ANGBINS + a-1]; //esto es para no sumar 2 veces
        }
    }

    //Comparacion entre simulaciones y los datos del Auger
    for(int i = 0; i < EBINS; i++){
        for(int j = 0; j < ANGBINS; j++){
            int idx = i*ANGBINS + j;
            float nEsp = 1.0*nEvSim[idx]/nSim; //numero de eventos promedio esperado en la distribucion isotropica
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            //! no se si es exactamente binomial esto (ver funcion Beta Incompleta)
            if(nObs) prob[idx] = binomialProbabilityGreaterThan(nAuger, nObs, 1.0*nEsp/nAuger);  
            else prob[idx] = 1.0;
        }
    }

    float pvalue = 1.0;
    //Calcula la probabilidad minima
    for(int i = 0; i < EBINS; i++){
        for(int j = 0; j < ANGBINS; j++){
            int idx = i*ANGBINS + j;
            if(prob[idx] < pvalue) pvalue = prob[idx];
        }
    }

    cout << "P-value: " << pvalue << endl;
}

void Analisis::targetedPenalization(){}