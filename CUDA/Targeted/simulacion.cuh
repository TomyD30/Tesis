#pragma once

#include "utils.cuh"

class Simulacion{
    private:
        curandStatePhilox4_32_10_t *devStates; // estado del generador curand (usando philox4, me genera 4 num aleatorios al mismo tiempo)

        // float f = 0.774279; //fraccion de cascadas verticales (sacada de datos reales)
        // float theta_minV = 0.0 , theta_maxV = 1.0/3.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
        // float theta_minI = 1.0/3.0 * M_PI , theta_maxI = 4.0/9.0 * M_PI; //angulo cenital minimo y maximo para cascadas inclinadas
    public:
        Simulacion();
        void initCurand(int, int);
        __device__ RayoCosmico RCisotropico();
};

void inicializarNumerosAleatorios(unsigned long long seed_);
void cambiarSemilla(int cambio);

// Calcula la fraccion de eventos verticales en los datos
void calcularFraccionVerticales(float *thsAuger, int nAuger);

__device__ static float fracVert = 0.7728201; //fraccion de cascadas verticales (calculada con HEFD_ICRC2023_20EeV_Id_sId_Neigh_POS_UTC_Th_Ph_RA_Dec_l_b_E)
__device__ const float theta_minV = 0.0 , theta_maxV = 1.0/3.0 * M_PI; //angulo cenital minimo y maximo para cascadas verticales
__device__ const float theta_minI = 1.0/3.0 * M_PI , theta_maxI = 4.0/9.0 * M_PI; //angulo cenital minimo y maximo para cascadas inclinadas

__device__ coordEc angsIsotropicos();