#pragma once

#include "utils.hpp"

class Simulacion{
    private:
        mt19937 gen; //generador de numeros aleatorios
        uniform_real_distribution<float> dist; //distribucion uniforme de 0 a 1

        float f = 0.774279; //fraccion de cascadas verticales (sacada de datos reales) //! volver a chequear este numero
        float theta_minV = 0.0 , theta_maxV = 1.0/3.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
        float theta_minI = 1.0/3.0 * M_PI , theta_maxI = 4.0/9.0 * M_PI; //angulo cenital minimo y maximo para cascadas inclinadas
    public:
        Simulacion();
        RayoCosmico RCisotropico();
};