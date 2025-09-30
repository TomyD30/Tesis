/* SCHEME RING
Codigo de https://healpix.sourceforge.io/downloads.php
*/


#include "healpix.hpp"

void pix2loc(int pix, double &z, double &phi, double &sth, bool &have_sth, int nside){
    have_sth=false;
    int npface = nside*nside;
    int ncap  = (npface-nside)<<1;
    double fact2 = 1.0/(3*nside*nside);
    double fact1 = (nside<<1)*fact2;
    int order = log2(nside);
    int npix = 12*npface;
    if (pix<ncap){// North Polar cap
        int iring = (1+sqrt(1+2*pix))/2; // counted from North pole
        int iphi  = (pix+1) - 2*iring*(iring-1);

        double tmp=(iring*iring)*fact2;
        z = 1.0 - tmp;
        if (z>0.99) { sth=sqrt(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (M_PI/2)/iring;
    }
    else if (pix<(npix-ncap)){ // Equatorial region
        int nl4 = 4*nside;
        int ip  = pix - ncap;
        int tmp = (order>=0) ? ip>>(order+2) : ip/nl4;
        int iring = tmp + nside,
        iphi = ip-nl4*tmp+1;
        // 1 if iring+nside is odd, 1/2 otherwise
        double fodd = ((iring+nside)&1) ? 1 : 0.5;

        z = (2*nside-iring)*fact1;
        phi = (iphi-fodd) * M_PI*0.75*fact1;
    }
    else{// South Polar cap
        int ip = npix - pix;
        int iring = (1+sqrt(2*ip-1))/2; // counted from South pole
        int iphi  = 4*iring + 1 - (ip - 2*iring*(iring-1));

        double tmp=(iring*iring)*fact2;
        z = tmp - 1.0;
        if (z<-0.99) { sth=sqrt(tmp*(2.-tmp)); have_sth=true; }
        phi = (iphi-0.5) * (M_PI/2)/iring;
    }
    if(phi >= 2*M_PI or phi < 0 or z > 1 or z < -1) {
        std::cout << "pix: " << pix << " z: " << z << " phi: " << phi << std::endl;
        std::cout << "Region: " << (pix<ncap ? "North Polar Cap" : (pix<(npix-ncap) ? "Equatorial region" : "South Polar Cap")) << std::endl;
        throw std::out_of_range("Coordenadas fuera de rango.");
    }
}

coordEsf pix2ang(int pix, int nside){
    double z, phi, sth;
    bool have_sth;
    pix2loc(pix,z,phi,sth,have_sth,nside);
    coordEsf pos;
    if(have_sth) {
        pos = {atan2(sth, z), phi};
    } else {
        pos = {acos(z), phi};
    }
    return pos;
}

double fmodulo(double x, double y) {
    double result = fmod(x, y); // Utiliza la función estándar fmod para calcular el módulo
    if (result < 0) {
        result += y; // Ajusta el resultado para que esté en el rango [0, y)
    }
    return result;
}
int loc2pix(double z, double phi, double sth, bool have_sth, int nside){
    double za = abs(z);
    double tt = fmodulo(phi*2.0/M_PI,4.0); // in [0,4)
    int npface = nside*nside;
    int ncap  = (npface-nside)<<1;
    double fact2 = 1.0/(3*nside*nside);
    double fact1 = (nside<<1)*fact2;
    int order = log2(nside);
    int npix = 12*npface;

    if (za<=2.0/3.0) // Equatorial region
        {
        int nl4 = 4*nside;
        double temp1 = nside*(0.5+tt);
        double temp2 = nside*z*0.75;
        int jp = int(temp1-temp2); // index of  ascending edge line
        int jm = int(temp1+temp2); // index of descending edge line

        // ring number counted from z=2/3
        int ir = nside + 1 + jp - jm; // in {1,2n+1}
        int kshift = 1-(ir&1); // kshift=1 if ir even, 0 otherwise

        int t1 = jp+jm-nside+kshift+1+nl4+nl4;
        int ip = (order>0) ?
        (t1>>1)&(nl4-1) : ((t1>>1)%nl4); // in {0,4n-1}

        return ncap + (ir-1)*nl4 + ip;
        }
    else  // North & South polar caps
        {
        double tp = tt-int(tt);
        double tmp = ((za<0.99)||(!have_sth)) ?
                    nside*sqrt(3*(1-za)) :
                    nside*sth/sqrt((1.+za)/3.);

        int jp = int(tp*tmp); // increasing edge line index
        int jm = int((1.0-tp)*tmp); // decreasing edge line index

        int ir = jp+jm+1; // ring number counted from the closest pole
        int ip = int(tt*ir); // in {0,4*ir-1}
        // planck_assert((ip>=0)&&(ip<4*ir),"must not happen");
        //ip %= 4*ir;

        return (z>0)  ?  2*ir*(ir-1) + ip  :  npix - 2*ir*(ir+1) + ip;
        }
}
int ang2pix(coordEsf pos, const int nside){
    return ((pos.ang1<0.01) || (pos.ang1 > 3.14159-0.01)) ?
        loc2pix(cos(pos.ang1),pos.ang2,sin(pos.ang1),true, nside) :
        loc2pix(cos(pos.ang1),pos.ang2,0.,false, nside);
}

coordEsf* obtenerPixeles(){
    coordEsf *pixeles = new coordEsf[NPIX];
    for(int i = 0; i < NPIX ; i++) pixeles[i] = pix2ang(i,NSIDE), pixeles[i].ang1 = M_PI/2 - pixeles[i].ang1; // Convierto a coordenadas celestes, despues si quiero eq o gal es por interpretacion
    return pixeles;
}