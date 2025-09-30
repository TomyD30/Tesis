#include "coords.hpp"

coordEsf cambioDeCoordenadas(const coordEsf &pos, string coordI, string coordF){
    double ang1, ang2;
    if(coordI == "gal" and coordF == "eq"){
        double l = pos.ang1, b = pos.ang2;

        double x = cos(b) * cos(l);
        double y = cos(b) * sin(l);
        double z = sin(b);

        double x_eq = GAL_TO_EQ[0][0]*x + GAL_TO_EQ[0][1]*y + GAL_TO_EQ[0][2]*z;
        double y_eq = GAL_TO_EQ[1][0]*x + GAL_TO_EQ[1][1]*y + GAL_TO_EQ[1][2]*z;
        double z_eq = GAL_TO_EQ[2][0]*x + GAL_TO_EQ[2][1]*y + GAL_TO_EQ[2][2]*z;

        double ra = fmod(atan2(y_eq, x_eq) + 2*M_PI, M_PI);
        double dec = asin(z_eq);

        ang1 = ra, ang2 = dec;
    }
    else if(coordI == "eq" and coordF == "gal"){
        double ra = pos.ang1, dec = pos.ang2;
        double x = cos(dec) * cos(ra);
        double y = sin(ra) * cos(dec);
        double z = sin(dec);
        
        // Matriz de transformación galácticas -> ecuatoriales
        double x_gal = EQ_TO_GAL[0][0]*x + EQ_TO_GAL[0][1]*y + EQ_TO_GAL[0][2]*z;
        double y_gal = EQ_TO_GAL[1][0]*x + EQ_TO_GAL[1][1]*y + EQ_TO_GAL[1][2]*z;
        double z_gal = EQ_TO_GAL[2][0]*x + EQ_TO_GAL[2][1]*y + EQ_TO_GAL[2][2]*z;
        
        double l = fmod(atan2(y_gal, x_gal) + 2*M_PI, 2*M_PI);
        double b = asin(z_gal);

        ang1 = l, ang2 = b;
    }
    else{
        cerr << "Error: Coordenadas no soportadas o mal especificadas." << endl;
        return {0, 0}; // Retorna coordenadas nulas en caso de error
    }
    return {ang1, ang2};
}