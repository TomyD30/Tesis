#include "utils.hpp"

RayoCosmico::RayoCosmico(coordEc p, float E_, float th_){
    posTierra = p;
    E = E_;
    th = th_;
}
RayoCosmicoXmax::RayoCosmicoXmax(coordEc p, float th_, float E_, double Xmax_){
    posTierra = p;
    E = E_;
    th = th_;
    Xmax = Xmax_;
}

void cargarDatosAuger(string NarchivoAuger, vector<RayoCosmico> &evAuger, float Emin, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float ra, dec, th, E;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) break;
        if(!hor) if(th > 60.0) continue;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E, th);
        evAuger.push_back(rc);
    }
    archivoAuger.close();
}
void cargarDatosAugerconXmax(string NarchivoAuger, vector<RayoCosmicoXmax> &evAuger, float Emin, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    unsigned long long id;
    float ra, dec, th, E;
    double Xmax;
    while(archivoAuger >> id >> th >> ra >> dec >> E >> Xmax){
        if(E < Emin) continue;
        if(!hor) if(th > 60.0) continue;
        RayoCosmicoXmax rc({ang_a_rad(ra), ang_a_rad(dec)}, th, E, Xmax);
        evAuger.push_back(rc);
    }
    archivoAuger.close();
}

const string elementos[5] = {"H", "He", "N", "Si", "Fe"};

fracs_E cargarFracsvsE(string Ncarpeta){
    vector<vector<float>> energiasElem;
    vector<vector<float>> fracsElem;
    for(int i = 0; i < 5; i++){
        string Narchivo = Ncarpeta + elementos[i] + ".dat";
        ifstream archivo(Narchivo);
        if(!archivo.is_open()){
            cout << "No se pudo abrir el archivo de fracs: " << Narchivo << endl;
            exit(1);
        }
        float E, f;
        vector<float> aux_energias, aux_fracs;
        while(archivo >> E >> f){
            aux_energias.push_back(E);
            aux_fracs.push_back(f);
        }
        energiasElem.push_back(aux_energias);
        fracsElem.push_back(aux_fracs);
        archivo.close();
    }
    return {energiasElem, fracsElem};
}
fracs_E_2 cargarFracsvsE_2(string Narchivo){
    vector<float> energias;
    vector<vector<float>> fracsElem;
    ifstream archivo(Narchivo);
    if(!archivo.is_open()){
        cout << "No se pudo abrir el archivo de fracs: " << Narchivo << endl;
        exit(1);
    }
    string header;
    getline(archivo, header); // leo la primera linea (header)
    float E, fH, fHe, fN, fSi, fFe;
    while(archivo >> E >> fH >> fHe >> fN >> fSi >> fFe){
        energias.push_back(E);
        vector<float> aux = {fH, fHe, fN, fSi, fFe};
        fracsElem.push_back(aux);
    }
    archivo.close();
    return {energias, fracsElem};
}


void fracsvsE(double E, float fracs[5], fracs_E datos){
    vector<vector<float>> energiasElem = datos.energiasElem;
    vector<vector<float>> fracsElem = datos.fracsElem;
    // Interpolacion lineal
    for(int i = 0; i < 5; i++){
        int j = 0;
        while(j < energiasElem[i].size() && energiasElem[i][j] < E) j++;
        if(j == 0){
            fracs[i] = fracsElem[i][0];
        }else if(j == energiasElem[i].size()){
            fracs[i] = fracsElem[i][energiasElem[i].size()-1];
        }else{
            fracs[i] = fracsElem[i][j-1] + (fracsElem[i][j] - fracsElem[i][j-1]) * (E - energiasElem[i][j-1]) / (energiasElem[i][j] - energiasElem[i][j-1]);
        }
    }
}
void fracsvsE_2(double E, float fracs[5], fracs_E_2 datos){
    vector<float> energias = datos.energias;
    vector<vector<float>> fracsElem = datos.fracsElem;
    // Interpolacion lineal
    for(int i = 0; i < 5; i++){
        int j = 0;
        while(j < energias.size() && energias[j] < E) j++;
        if(j == 0){
            fracs[i] = fracsElem[0][i];
        }else if(j == energias.size()){
            fracs[i] = fracsElem[energias.size()-1][i];
        }else{
            fracs[i] = fracsElem[j-1][i] + (fracsElem[j][i] - fracsElem[j-1][i]) * (E - energias[j-1]) / (energias[j] - energias[j-1]);
        }
    }
}


double determinarElemento(float fracs[5]){
    // Determina el elemento a partir de las fracciones
    float fTot = 0.0;
    for(int i = 0; i < 5; i++) fTot += fracs[i];
    float r = fTot*rand()/RAND_MAX;
    if(r <= fracs[0]) return 1.00794; // H
    else if(r <= fracs[0] + fracs[1]) return 4.002602; // He
    else if(r <= fracs[0] + fracs[1] + fracs[2]) return 14.00685; // N
    else if(r <= fracs[0] + fracs[1] + fracs[2] + fracs[3]) return 28.0855; // Si
    else return 55.845; // Fe
}

float anguloEntreDosPuntos(coordEc p1, coordEc p2){
    float cos_d = sin(p1.dec) * sin(p2.dec) + cos(p1.dec) * cos(p2.dec) * cos(p1.ra - p2.ra);
    if(cos_d > 1) cos_d = 1;
    else if(cos_d < -1) cos_d = -1;
    return acos(cos_d);
}

float ang_a_rad(float ang){
    return ang*M_PI/180;
}