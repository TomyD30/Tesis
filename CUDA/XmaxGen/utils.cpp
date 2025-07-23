#include "utils.hpp"

RayoCosmico::RayoCosmico(coordEc p, float E_, float th_){
    posTierra = p;
    E = E_;
    th = th_;
}

void cargarDatosAuger(string NarchivoAuger, vector<RayoCosmico> &evAuger, float Emin, bool hor){
    ifstream archivoAuger(NarchivoAuger);
    if(!archivoAuger.is_open()){
        cout << "No se pudo abrir el archivo del Auger: " << NarchivoAuger << endl;
        exit(1);
    }
    float ra, dec, th, E;
    int i = 1;
    while(archivoAuger >> ra >> dec >> th >> E){
        if(E < Emin) break;
        if(!hor) if(th > 60.0) continue;
        RayoCosmico rc({ang_a_rad(ra), ang_a_rad(dec)}, E, th);
        evAuger.push_back(rc);
    }
    archivoAuger.close();
}

string elementos[5] = {"H", "He", "N", "Si", "Fe"};
vector<vector<float>> energiasElem;
vector<vector<float>> fracsElem;

void cargarFracsvsE(string Ncarpeta){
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
}

void fracsvsE(double E, float fracs[5]){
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