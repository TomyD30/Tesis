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
        if(E < Eth){ //cuento cuantos eventos hay en cada energia
            nEvxE[(int)(Eth-Emin)] = nAuger; 
            i++; 
            Eth = EBusq[EBINS-i];
        }
        nAuger++;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E);
        evAuger.push_back(rc);
    }
    nEvxE[0] = nAuger;
    archivoAuger.close();
}

void Analisis::separarEventos(coordEc obj, int* nEvxEyA){
    for(int i = 0; i < nAuger; i++){
        float d = anguloEntreDosPuntos(obj, evAuger[i].posTierra)*180/M_PI;
        int angbin = angBin(d);
        int ebin = min(evAuger[i].E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        int idx = ebin*ANGBINS + angbin;
        if(angbin < ANGBINS) nEvxEyA[idx]++;
    }
    // sumo lo que falta (cumulativo)
    sumarCumulativo(nEvxEyA,EBINS,ANGBINS);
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
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    int *nEvAuger = new int[EBINS*ANGBINS](); //guarda el numero de eventos observados por el Auger por cada bin de energia y angulo
    separarEventos(obj, nEvAuger);
    ofstream archivo("evAuger_CenA");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo << nEvAuger[e*ANGBINS+a] << " ";
        }
        archivo << endl;
    }
    archivo.close();

    float prob[EBINS*ANGBINS]; //guarda las probabilidades de que los eventos medidos por el Auger sean observados asumiendo una dist isotropica, por cada bin de energia y angulo

    //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
    //OJO: deberia chequear que no se pase del limite del int maximo
    int nEvSim[EBINS*ANGBINS]; //guarda el numero de eventos simulados por cada bin de energia y angulo
    for(int i = 0; i < EBINS*ANGBINS; i++) nEvSim[i] = 0;

    //Loop sobre el numero de simulaciones isotropicas
    for(int n = 0; n < nSim; n++){
        for(int e = 0; e < EBINS; e++){
            for(int i = (e == EBINS-1? 0 : nEvxE[e+1]); i < nEvxE[e]; i++){
                RayoCosmico rcSim = simulacion.RCisotropico();
                float d = anguloEntreDosPuntos(obj, rcSim.posTierra)*180/M_PI;
                int angbin = angBin(d);
                if(angbin < ANGBINS) nEvSim[e*ANGBINS + angbin]++; //primero solo sumo en el bin limite y despues sumo lo que falta
            }
        }
        //creo que no hace falta hacer nada mas dentro de este loop, solo hago simulaciones para calcular la probabilidad esperada
    }
    // sumo lo que falta (cumulativo)
    sumarCumulativo(nEvSim,EBINS,ANGBINS);
    //Comparacion entre simulaciones y los datos del Auger
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            float nEsp = 1.0*nEvSim[idx]/nSim; //numero de eventos promedio esperado en la distribucion isotropica
            int nObs = nEvAuger[idx];
            // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
            if(nObs != 0) prob[idx] = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp/nEvxE[e]); //? cual es el n de la binomial y por que  
            else prob[idx] = 1.0;

        }
    }
    ofstream archivo2("pvalues");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo2 << prob[e*ANGBINS+a] << " ";
        }
        archivo2 << endl;
    }
    archivo2.close();
    ofstream archivo3("nEsp");
    for(int e = 0 ; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            archivo3 << 1.0*nEvSim[e*ANGBINS+a]/nSim << " ";
        }
        archivo3 << endl;
    }
    archivo3.close();

    pvalue = 1.0;
    int eMin, aMin;
    //Calcula la probabilidad minima
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            if(prob[idx] < pvalue) pvalue = prob[idx], eMin = e, aMin = a;
        }
    }

    cout << "P-value: " << pvalue << " en Eth=" << EBusq[eMin] << " y Ang=" << angBusq[aMin] << endl;
    cout << "Se observan " << nEvAuger[eMin*ANGBINS+aMin] << " eventos y se esperaban " << 1.0*nEvSim[eMin*ANGBINS+aMin]/nSim << endl;
    free(nEvAuger);
}

void Analisis::targetedPenalization(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    float nEsp[EBINS*ANGBINS];
    ifstream archivo("nEsp");
    for(int e = 0; e < EBINS; e++){
        for(int a = 0; a < ANGBINS; a++){
            int idx = e*ANGBINS + a;
            archivo >> nEsp[idx];
        }
    }

    float prob;
    float postTrial = 0.0;

    //Loop sobre el numero de simulaciones isotropicas
    for(int n = 0; n < nSim; n++){
        if(n%(nSim/10) == 0) cout << n << endl;
        //los datos se guardan en un formato pensando en una matriz donde cada fila es la energia y las columnas los angulos
        int nEvSim[EBINS*ANGBINS]; //guarda el numero de eventos simulados por cada bin de energia y angulo
        for(int i = 0; i < EBINS*ANGBINS; i++) nEvSim[i] = 0;
        for(int e = 0; e < EBINS; e++){
            for(int i = (e == EBINS-1? 0 : nEvxE[e+1]); i < nEvxE[e]; i++){
                RayoCosmico rcSim = simulacion.RCisotropico();
                float d = anguloEntreDosPuntos(obj, rcSim.posTierra)*180/M_PI;
                int angbin = angBin(d);
                if(angbin < ANGBINS) nEvSim[e*ANGBINS + angbin]++; //primero solo sumo en el bin limite y despues sumo lo que falta
            }
        }
        sumarCumulativo(nEvSim,EBINS,ANGBINS);    
        //Comparacion entre la simulacion y los valores medios obtenidos en p-value
        float localMin = 1.0;
        for(int e = 0; e < EBINS; e++){
            for(int a = 0; a < ANGBINS; a++){
                int idx = e*ANGBINS + a;
                int nObs = nEvSim[idx]; 
                // (Cen A) probabilidad binomial de observar nObs o mas eventos en una distribucion isotropica
                if(nObs != 0) prob = binomialProbabilityGreaterThan(nEvxE[e], nObs, nEsp[idx]/nEvxE[e]); //? cual es el n de la binomial y por que  
                else prob = 1.0;
                if(prob < localMin) localMin = prob;
            }
        }
        if(localMin <= pvalue) postTrial += 1.0/nSim;
    }

    cout << "Post-trial: " << postTrial << endl;
}

void Analisis::calcularnEvxE(int* nEvxE, vector<RayoCosmico2> &datosAuger){
    //cuento cuantos eventos hay por bin de energia, teniendo en cuenta que no estan ordenados por energia
    for(int i = 0; i < datosAuger.size(); i++){
        int ebin = min(datosAuger[i].E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        for(int e = 0; e <= ebin; e++) nEvxE[e]++;
    }
}

void Analisis::separarEventos2(coordEc obj, int* nEvxEyA, vector<RayoCosmico2> &datosAuger){
    for(int i = 0; i < datosAuger.size(); i++){
        float d = anguloEntreDosPuntos(obj, datosAuger[i].posTierra)*180/M_PI;
        int angbin = angBin(d);
        int ebin = min(datosAuger[i].E - EBusq[0],EBusq[EBINS-1] - EBusq[0]);
        int idx = ebin*ANGBINS + angbin;
        if(angbin < ANGBINS) nEvxEyA[idx]++;
    }
    // sumo lo que falta (cumulativo)
    sumarCumulativo(nEvxEyA,EBINS,ANGBINS);
}

void Analisis::porRigidez(){
    // Coordenadas del objeto a estudiar
    float alphaObj = ang_a_rad(201.4), deltaObj = ang_a_rad(-43.0);
    coordEc obj{alphaObj, deltaObj};

    ifstream archivo("../Datos/datos2022_38EeV_R.dat");
    vector<RayoCosmico2> datosAuger;
    float ra, dec, E, R;
    int binth;
    int Nbinsth = 5; //la cantidad de bins que separo en sen2(th)
    vector<RayoCosmico2> datosAuger_bin[Nbinsth+1];
    while(archivo >> ra >> dec >> E >> R >> binth){
        // if(E < 41.0) continue;
        RayoCosmico2 rc;
        rc.posTierra = {ang_a_rad(ra), ang_a_rad(dec)};
        rc.E = E;
        rc.R = R;
        rc.binth = binth;
        datosAuger_bin[binth].push_back(rc);
        nAuger++; //! ojo que esto deberia ver que no se solape con cargarDatosAuger();
    }
    cout << "Numero de eventos total: " << nAuger << endl;
    int N = nAuger - datosAuger_bin[0].size();
    cout << "Datos con rigidez: " << N << endl;

    pvalueData pv = {2.1e-7, 38.0, 27.0}; //!

    ofstream archivo2("Resultados/pvalues_R.dat");
    //loop sobre porcentaje de livianos que voy a descartar
    for(int p = 0; p <= 100; p += 10){
        // if(p != 0){
        //     int evASacar = (1.0*p/100)*N/Nbinsth; 
        //     for(int bin = 1; bin <= Nbinsth; bin++){
        //         for(int i = (1.0*(p-10)/(100.0*Nbinsth))*N; i < (1.0*p/(100.0*Nbinsth))*N; i++){
        //             if(datosAuger_bin[bin].size() != 0) datosAuger_bin[bin].pop_back();
        //         }
        //     }
        // }
        for(int i = 0; i < datosAuger_bin[0].size(); i++){ // de los de rigidez = 0 agrego todos
            datosAuger.push_back(datosAuger_bin[0][i]);
        }
        int evASacar = (1.0*p/100)*N/Nbinsth; // numero de eventos a sacar por bin
        for(int bin = 1; bin <= Nbinsth; bin++){
            for(int i = 0; i < datosAuger_bin[bin].size() - evASacar; i++){
                datosAuger.push_back(datosAuger_bin[bin][i]);
            }
        }
        int nEvxE_2[EBINS]; //temporal
        for(int i = 0; i < EBINS; i++) nEvxE_2[i] = 0;
        calcularnEvxE(nEvxE_2,datosAuger);
        int *nEvAuger_2 = new int[EBINS*ANGBINS]();
        separarEventos2(obj, nEvAuger_2, datosAuger);
        int nEvSim[EBINS*ANGBINS];
        for(int i = 0; i < EBINS*ANGBINS; i++) nEvSim[i] = 0;
        for(int n = 0; n < nSim; n++){ //! hace falta generarlo para cada porcentaje? capaz puedo usar el mismo
            int eMin = pv.Eth - EBusq[0]; //solo me interesa calcular en la ventana del pvalue por lo que solo sumo a partir de ese bin
            for(int i = 0; i < nEvxE_2[eMin]; i++){
                RayoCosmico rcSim = simulacion.RCisotropico();
                float d = anguloEntreDosPuntos(obj, rcSim.posTierra)*180/M_PI;
                int angbin = angBin(d);
                if(angbin < ANGBINS) nEvSim[eMin*ANGBINS + angbin]++; //primero solo sumo en el bin limite y despues sumo lo que falta
            }
        }
        sumarCumulativo(nEvSim,EBINS,ANGBINS);
        int ebin_pv = pv.Eth - EBusq[0];
        int angbin = angBin(pv.ang) - 1; // el -1 es porque el angulo es el limite superior del bin
        int idx = ebin_pv*ANGBINS + angbin;
        float nEsp = 1.0*nEvSim[idx]/nSim;
        int nObs = nEvAuger_2[idx];
        float pvalue_2;
        if(nObs != 0) pvalue_2 = binomialProbabilityGreaterThan(nEvxE_2[ebin_pv], nObs, nEsp/nEvxE_2[ebin_pv]);
        else pvalue_2 = 1.0;
        cout << "Porcentaje: " << p << " | nEv: " << datosAuger.size() << " | p-value: " << pvalue_2 << endl;
        archivo2 << p << " " << pvalue_2 << endl;
        free(nEvAuger_2);
        datosAuger.clear();
    }
    archivo2.close();
}