/*
    Codigo que va a contener todos los analisis
*/

#include "analisis.hpp"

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

void Analisis::cargarDatosAuger(string NarchivoAuger , float Emin){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float E, alpha, delta;
    float Eth = EBusq[EBINS-1];
    while(archivoAuger >> alpha >> delta >> E){ //! CHEQUEAR FORMATO DATOS
        if(E < Emin) break;
        if(E < Eth) nEvxE[(int)(Eth-Emin)] = nAuger , Eth--; //cuento cuantos eventos hay en cada energia
        nAuger++;
        evAuger.push_back({{alpha, delta}, E});
    }
    nEvxE[0] = nAuger;
    archivoAuger.close();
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

void Analisis::separarEventos(coordEc obj, int* nEvxEyA){
    for(int i = 0; i < nAuger; i++){
        float d = anguloEntreDosPuntos(obj, evAuger[i].posTierra)*180/M_PI;
        int angbin = angBin(d);
        int idx = (int)(evAuger[i].E - EBusq[0]) + angbin;
        nEvxEyA[idx]++;
    }
}

// (Por ahora) Solo Cen A
void Analisis::targetedPValue(){
    // Coordenadas del objeto a estudiar
    float alphaObj = 0.0, deltaObj = 0.0;
    coordEc obj{alphaObj, deltaObj};

    //! Falta
    int nEvAuger[EBINS*ANGBINS]; //guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, nEvAuger);

    float prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados por casualidad asumiendo una dist isotropica, por cada bin de energia y angulo

    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    //OJO: deberia chequear que no se pase del limite del int maximo
    int nEvSim[EBINS*ANGBINS]; //guarda el numero de eventos simulados por cada bin de energia y angulo

    //Loop sobre el numero de simulaciones isotropicas
    for(int n = 0; n < nSim; n++){
        for(int e = 0; e < EBINS; e++){
            float Eth = EBusq[e];
            for(int i = 0; i < nEvxE[e]; i++){
                coordEc rcSim = randEc();
                float d = anguloEntreDosPuntos(obj, rcSim)*180/M_PI;
                //! aca hay que ver que la declinacion pueda ser vista por el Auger, ver si se puede hacer como antes
                int angbin = angBin(d);
                nEvSim[e*ANGBINS + angbin]++; //primero solo sumo en el bin limite y despues sumo lo que falta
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
            int nExp = nEvSim[idx];
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            prob[idx] += binomialProbabilityGreaterThan(nAuger-nObs+1, nObs, 1.0*nExp/nAuger); //? por que nAuger-nObs+1?          
        }
    }

    float pvalue;
    //Calcula la probabilidad minima
    for(int i = 0; i < EBINS; i++){
        for(int j = 0; j < ANGBINS; j++){
            int idx = i*ANGBINS + j;
            if(prob[idx] < pvalue) pvalue = prob[idx];
        }
    }
}