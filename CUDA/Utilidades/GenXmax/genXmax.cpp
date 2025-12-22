#include "genXmax.hpp"

static mt19937 gen;
static uniform_real_distribution<double> dist_uniforme(0.0, 1.0);
static normal_distribution<double> dist_normal(0.0, 1.0);
static bool generador_inicializado = false;
void inicializarGenerador(unsigned long seed){
    gen.seed(seed);
    generador_inicializado = true;
}

bool VERB = 0;
long SEED = -1;

//#################################################
//# Constants
//#################################################

static const double cH0 = 4258.4;   // Mpc
const char *VERSION = "3.1";

/* Precision in I/O tasks */
int PRECISION = 10;

bool isinf2(const double x){ return (x == x+1 && x != 0); }
bool isnan2(const double x){ return (x != x); }

//// PARAMETERS FOR XMAX /////
static const double EREF = 1e19;

// QGSJETII

static const double a0lq = 0.856737;
static const double a1lq = 0.68618;
static const double a2lq = -0.0399485;
static const double b0lq = 0.178788;
static const double b1lq = 0.0758032;
static const double b2lq = -0.013004;

static const double a0mq = 758.444;
static const double a1mq = -10.692;
static const double a2mq = -1.253;
static const double b0mq = 48.892;
static const double b1mq = 0.02;
static const double b2mq = 0.179;
static const double c0mq = -2.346;
static const double c1mq = 0.348;
static const double c2mq = -0.086; 

static const double a0sq = 39.0328;
static const double a1sq = 7.45191;
static const double a2sq = -2.17575;
static const double b0sq = 4.39232;
static const double b1sq = -1.68808;
static const double b2sq = 0.170133;



// QGSJETII-04
static const double a0lq4 = 0.699;
static const double a1lq4 = 0.697;
static const double a2lq4 = -0.007;
static const double b0lq4 = 0.070;
static const double b1lq4 = -0.028;
static const double b2lq4 = 0.021;

static const double a0mq4 = 760.023;
static const double a1mq4 = -12.107;
static const double a2mq4 = -1.364;
static const double b0mq4 = 57.973;
static const double b1mq4 = -1.836;
static const double b2mq4 = 0.349;
static const double c0mq4 = -0.355;
static const double c1mq4 = 0.273;
static const double c2mq4 = -0.137; 

static const double a0sq4 = 36.355;
static const double a1sq4 = 12.199;
static const double a2sq4 = -2.876;
static const double b0sq4 = 0.600;
static const double b1sq4 = -1.221;
static const double b2sq4 = 0.276;


//Sybill
static const double a0ls = 0.682908;
static const double a1ls = 0.277991;
static const double a2ls = 0.011785;
static const double b0ls = 0.00795706;
static const double b1ls = 0.0514181;
static const double b2ls = 0.00303268;

static const double a0ms = 770.104;
static const double a1ms = -15.873;
static const double a2ms = -0.960;
static const double b0ms = 58.668;
static const double b1ms = -0.124;
static const double b2ms = -0.023;
static const double c0ms = -1.423;
static const double c1ms = 0.163;
static const double c2ms = -0.191;


static const double a0ss = 31.717;
static const double a1ss = 1.33539;
static const double a2ss = -0.601422;
static const double b0ss = -1.91177;
static const double b1ss = 0.00725973;
static const double b2ss = 0.0864353;



//Epos
static const double a0le = 0.537829;
static const double a1le = 0.52411;
static const double a2le = 0.0468013;
static const double b0le = 0.00941438;
static const double b1le = 0.0233692;
static const double b2le = 0.00999622;

static const double a0me = 780.013;
static const double a1me = -11.488;
static const double a2me = -1.906;
static const double b0me = 61.911;
static const double b1me = -0.098;
static const double b2me = 0.038;
static const double c0me = -0.405;
static const double c1me = 0.163;
static const double c2me = -0.095;

static const double a0se = 28.8526;
static const double a1se = 8.10448;
static const double a2se = -1.92435;
static const double b0se = -0.0827813;
static const double b1se = -0.960622;
static const double b2se = 0.214701;


//Epos-LHC (actualizados)
static const double a0leLHC = 0.641;
static const double a1leLHC = 0.220;
static const double a2leLHC = 0.171;
static const double b0leLHC = 0.073;
static const double b1leLHC = 0.035;
static const double b2leLHC = -0.013;

static const double a0meLHC = 775.457;
static const double a1meLHC = -10.399;
static const double a2meLHC = -1.753;
static const double b0meLHC = 58.529;
static const double b1meLHC = -0.826;
static const double b2meLHC = 0.231;
static const double c0meLHC = -1.408;
static const double c1meLHC = 0.226;
static const double c2meLHC = -0.100;

static const double a0seLHC = 32.263;
static const double a1seLHC = 3.943;
static const double a2seLHC = -0.864;
static const double b0seLHC = 1.275;
static const double b1seLHC = -1.812;
static const double b2seLHC = 0.232;


// Parametros actualizados 
const vector<string> MODELS = {"eposlhc","qgsjetII04","sibyll2.3c", "sibyll2.3d"};
const double a_mu[4][3] = { {775.457, -10.399, -1.753}, {758.650, -12.357, -1.2454}, {788.561, -14.871, -1.224}, {785.852, -15.5994, -1.06906}};
const double b_mu[4][3] = { {58.529, -0.826,  0.231}, {56.594, -1.012, 0.229}, {59.924, -0.287, 0.0673}, {60.5929, -0.786014, 0.200728}};
const double c_mu[4][3] = { {-1.408,  0.226, -0.100}, {-0.535, -0.173, -0.0192}, {-0.959, 0.211,  -0.0648}, {-0.689462, -0.294794, 0.0399432}};

const double a_sigma[4][3] = { {32.263, 3.943, -0.864}, {35.424, 6.759, -1.462}, {40.810, -0.975, -0.617}, {41.0345, -2.17329, -0.306202}};
const double b_sigma[4][3] = { {1.275, -1.812, 0.232}, {-0.796, 0.202, -0.0143}, {-0.497, -0.774, 0.149}, {-0.309466, -1.16496, 0.225445}};
const double c_sigma[4][3] = { {0., 0., 0.}, {0., 0., 0.}, {0., 0., 0.}, {0., 0., 0.}};

const double a_lambda[4][3] = { {0.641, 0.220, 0.171}, {0.672, 0.374, 0.0753}, {0.783, 0.285,-0.0043}, {0.799493, 0.235235,0.00856884}};
const double b_lambda[4][3] = { {0.0726, 0.0353, -0.0131}, {0.0304, 0.0474, -0.0006}, {0.0587, 0.0224, -0.0041}, {0.0632135, -0.0012847, 0.000330525}};
const double c_lambda[4][3] = { {0., 0., 0.}, {0., 0.,0.}, {0., 0., 0.}, {0., 0., 0.}};

//////////////////////////////

//// PARAMETERS FOR XMAX OF PHOTONS /////
/* //old  param
static const double a0m = -22083.2692;
static const double a1m = 3863.2332;
static const double a2m = -222.2869;
static const double a3m = 4.3550;
static const double a0s = -6053.2070;
static const double a1s = 1097.0370;
static const double a2s = -65.7840;
static const double a3s = 1.3139;
//////////////////////////////

*/

//// PARAMETERS FOR XMAX OF PHOTONS /////
static const double a0m = - 3.16e4;
static const double a1m = 5.50e3;
static const double a2m = - 3.16e2;
static const double a3m =  6.14;
static const double a0s = 41.0;  
static const double a1s = 17.4; 
static const double a2s = 4.10;
//////////////////////////////


double MU = 0;
double SIGMA = 0;
double LAMBDA = 0;
double MIN = 0;
double MAX = 0;
double STEP = 0;
double S = 10;
static const int POINTS = 20000;
double (*vGumbel) = new double [POINTS];

double gammln(const double xx){
    // Numerical Recipes 3rd Edition
    // ln of Gamma function
    int j; 
    double x,tmp,y,ser; 

    static const double cof[14]={57.1562356658629235,-59.5979603554754912, 
    14.1360979747417471,-0.491913816097620199,.339946499848118887e-4, 
    .465236289270485756e-4,-.983744753048795646e-4,.158088703224912494e-3, 
    -.210264441724104883e-3,.217439618115212643e-3,-.164318106536763890e-3, 
    .844182239838527433e-4,-.261908384015814087e-4,.368991826595316234e-5}; 

    if (xx <= 0) throw("bad arg in gammln"); 
    y=x=xx; 
    tmp = x+5.24218750000000000; //Rational 671/128. 
    tmp = (x+0.5)*log(tmp)-tmp; 
    ser = 0.999999999999997092; 
    for (j=0;j<14;j++) ser += cof[j]/++y; 
    
    return tmp+log(2.5066282746310005*ser/x); 
} 

double gamma(double x){
    return exp( gammln(x) );
}

double GG(double x){
    double z = (x-MU)/SIGMA;
    
    return (1./SIGMA)*(pow(LAMBDA,LAMBDA)/gamma(LAMBDA))*pow(exp(-z-exp(-z)),LAMBDA);
}

double GenGumbel(){ //genera un numero aleatorio siguiendo la dist de gumbel a partir de la funcion dibujada con puntos
    double rnd = dist_uniforme(gen);
    int pivot = (int)(0.5*POINTS);
    int m = 0;
    int M = POINTS;
    
    while(1){
        //cerr << "v[" << pivot << "] = " << vGumbel[m] << " < "  << rnd << " < " << vGumbel[M] << " \t" << m << "  " << M << endl;
        if(rnd<vGumbel[pivot]){
            M = pivot;
            pivot = (int)(0.5*(M+m));
        }else{
            m = pivot;
            pivot = (int)(0.5*(M+m));
        }
        
        if(rnd>=vGumbel[pivot] && rnd<vGumbel[pivot+1]){
            //cerr << "FOUND " << "v[" << pivot << "] = " << vGumbel[pivot] << " < "  << rnd << " < " << vGumbel[pivot+1] << " \t" << pivot  << endl;            
            break;
        }
    }
    
    return MIN + (MAX-MIN)*(double)pivot/POINTS;
}

// double GenGumbel_(double mu, double sigma, double lambda){ 
//     double rnd = 0;

//     rnd = -(double)log( -log( Uniform(1e-16,1) ) )/lambda;
    
//     return rnd*sigma + mu;
// }

void XmaxNuclei(double A, double E, int M){ //fija los parametros a usar para generar la gumbel
    // Gumbel parameterization for xmax
    // double lambda = 0;
    // double mu = 0;
    // double sigma = 0;
    
    // if ( M == 0 ){
    //     // QGSJetII-03
    //   lambda = ( a0lq + a1lq*log(A) + a2lq*log(A)*log(A) ) + ( b0lq + b1lq*log(A) + b2lq*log(A)*log(A) )*log10((double)E/EREF);
    //   mu = ( a0mq + a1mq*log(A) + a2mq*log(A)*log(A) ) + ( b0mq + b1mq*log(A) + b2mq*log(A)*log(A) )*log10((double)E/EREF) + ( c0mq + c1mq*log(A) + c2mq*log(A)*log(A) )*log10((double)E/EREF)*log10((double)E/EREF);
    //   sigma = ( a0sq + a1sq*log(A) + a2sq*log(A)*log(A) ) + ( b0sq + b1sq*log(A) + b2sq*log(A)*log(A) )*log10((double)E/EREF);
    // }
    // else  if ( M==1 ){
    //     // QGSJetII-04
    //    lambda = ( a0lq4 + a1lq4*log(A) + a2lq4*log(A)*log(A) ) + ( b0lq4 + b1lq4*log(A) + b2lq4*log(A)*log(A) )*log10((double)E/EREF);
    //    mu = ( a0mq4 + a1mq4*log(A) + a2mq4*log(A)*log(A) ) + ( b0mq4 + b1mq4*log(A) + b2mq4*log(A)*log(A) )*log10((double)E/EREF) + ( c0mq4 + c1mq4*log(A) + c2mq4*log(A)*log(A) )*log10((double)E/EREF)*log10((double)E/EREF);
    //    sigma = ( a0sq4 + a1sq4*log(A) + a2sq4*log(A)*log(A) ) + ( b0sq4 + b1sq4*log(A) + b2sq4*log(A)*log(A) )*log10((double)E/EREF);

    // } else if ( M == 2 ) {
    //     // Sybyll 2.1
    //     lambda = ( a0ls + a1ls*log(A) + a2ls*log(A)*log(A) ) + ( b0ls + b1ls*log(A) + b2ls*log(A)*log(A) )*log10((double)E/EREF);
    //     mu = ( a0ms + a1ms*log(A) + a2ms*log(A)*log(A) ) + ( b0ms + b1ms*log(A) + b2ms*log(A)*log(A) )*log10((double)E/EREF)  + ( c0ms + c1ms*log(A) + c2ms*log(A)*log(A) )*log10((double)E/EREF)*log10((double)E/EREF);                    
    //     sigma = ( a0ss + a1ss*log(A) + a2ss*log(A)*log(A) ) + ( b0ss + b1ss*log(A) + b2ss*log(A)*log(A) )*log10((double)E/EREF);

    // }else if (M == 3) {
    //     // Epos 1.99
    //     lambda = ( a0le + a1le*log(A) + a2le*log(A)*log(A) ) + ( b0le + b1le*log(A) + b2le*log(A)*log(A) )*log10((double)E/EREF);
    //     mu = ( a0me + a1me*log(A) + a2me*log(A)*log(A) ) + ( b0me + b1me*log(A) + b2me*log(A)*log(A) )*log10((double)E/EREF)  + ( c0me + c1me*log(A) + c2me*log(A)*log(A) )*log10((double)E/EREF)*log10((double)E/EREF);                    
    //     sigma = ( a0se + a1se*log(A) + a2se*log(A)*log(A) ) + ( b0se + b1se*log(A) + b2se*log(A)*log(A) )*log10((double)E/EREF);

    // } else if (M == 4 ) {
    //   //epos-LHC
    //   lambda = ( a0leLHC + a1leLHC*log(A) + a2leLHC*log(A)*log(A) ) + ( b0leLHC + b1leLHC*log(A) + b2leLHC*log(A)*log(A) )*log10((double)E/EREF);
    //   mu = ( a0meLHC + a1meLHC*log(A) + a2meLHC*log(A)*log(A) ) + ( b0meLHC + b1meLHC*log(A) + b2meLHC*log(A)*log(A) )*log10((double)E/EREF) + ( c0meLHC + c1meLHC*log(A) + c2meLHC*log(A)*log(A) )*log10((double)E/EREF)*log10((double)E/EREF);                    
    //   sigma = ( a0seLHC + a1seLHC*log(A) + a2seLHC*log(A)*log(A) ) + ( b0seLHC + b1seLHC*log(A) + b2seLHC*log(A)*log(A) )*log10((double)E/EREF);

    // } else { 
    //   cerr << "wrong model! " << endl; exit(0); }

    double lnA = log(A);
    double lE = log10((double)E/EREF); // E in eV, EREF in eV

    double p0_mu = a_mu[M][0] + a_mu[M][1]*lnA + a_mu[M][2]*lnA*lnA;
    double p1_mu = b_mu[M][0] + b_mu[M][1]*lnA + b_mu[M][2]*lnA*lnA;
    double p2_mu = c_mu[M][0] + c_mu[M][1]*lnA + c_mu[M][2]*lnA*lnA;
    
    double p0_sigma = a_sigma[M][0] + a_sigma[M][1]*lnA + a_sigma[M][2]*lnA*lnA;
    double p1_sigma = b_sigma[M][0] + b_sigma[M][1]*lnA + b_sigma[M][2]*lnA*lnA;
    double p2_sigma = c_sigma[M][0] + c_sigma[M][1]*lnA + c_sigma[M][2]*lnA*lnA;
    
    double p0_lambda = a_lambda[M][0] + a_lambda[M][1]*lnA + a_lambda[M][2]*lnA*lnA;
    double p1_lambda = b_lambda[M][0] + b_lambda[M][1]*lnA + b_lambda[M][2]*lnA*lnA;
    double p2_lambda = c_lambda[M][0] + c_lambda[M][1]*lnA + c_lambda[M][2]*lnA*lnA;
        
    double mu = p0_mu + p1_mu*lE + p2_mu*lE*lE;
    double sigma = p0_sigma + p1_sigma*lE + p2_sigma*lE*lE;
    double lambda = p0_lambda + p1_lambda*lE + p2_lambda*lE*lE;
  
    MU = mu;
    LAMBDA = lambda;
    SIGMA = sigma;
    
    MIN = MU-2*S*SIGMA;
    MAX = MU+3*S*SIGMA;
    STEP = (double)(MAX-MIN)/POINTS;

    //cout << "  " << mu << "  "  << lambda << "  " << sigma << endl;
}

void XmaxPhoton(double E, int M){
    // Gumbel parameterization for xmax   
    double lambda = 1;
    double mu = 0;
    double sigma = 0;    
       
    mu = a0m + a1m*E + a2m*E*E + a3m*E*E*E;  
    //    sigma = a0s + a1s*E + a2s*E*E + a3s*E*E*E;   //old
    if (E<a1s) 
      sigma = a0s;
    else sigma = a0s + a2s*E*E*E;
    
    MU = mu;
    SIGMA = sigma;
    LAMBDA = lambda;
    
    MIN = MU-2*S*SIGMA;
    MAX = MU+3*S*SIGMA;
    STEP = (double)(MAX-MIN)/POINTS;
}
///////////////////////////////////////////

void GenXmax(long N, double E, double A, int MODEL, int XFLAG, double *Xmaxs){
    if(!generador_inicializado){
        cout << "ATENCIÓN: generador no inicializado, se inicializa con semilla aleatoria (recomendado iniciarlo manualmente)" << endl;
        inicializarGenerador();
    }
    // set global parameters for generating Gumbel variates
    if(A==0){
        XmaxPhoton(E, MODEL);
    }else{
        XmaxNuclei(A,E,MODEL);
    }

    int n = 0;
    vGumbel[n] = GG(MIN);
    n++;
    //MIN=0;MAX=20;STEP=(double)(MAX-MIN)/POINTS;
    for(double x=MIN+STEP; x<MAX; x+=STEP){ //dibuja la dist. de gumbel dados los parametros
        vGumbel[n] = vGumbel[n-1] + GG(x);
        vGumbel[n-1] = (double)vGumbel[n-1]/(POINTS/(MAX-MIN));
        //cout << x << " " << vGumbel[n-1] << endl;
        n++;
    }

// Adding Universality accuracy
// f(x)=(a-b)+b*exp(-(x-19)*c)-3.5
//  a=46 
//  b=28
//  c=1.35
// FROM DATA
// b=34
// d=5.5
// Removing elongation rate
    // double a=46;
    // double b=28;
    // double c=1.35;
    // double d=3.5;
    // if (XFLAG==2) {
    //   b=34;
    //   d=5.5;
    // }
    // double myrms=(a-b)+b*exp(-(log10(E)-19)*c)-d;
    // if (XFLAG==3) myrms=20;
    // if (XFLAG==0) myrms=0;
//cerr << myrms << endl;
//    for( long i=0; i<N; i++ ) cout << GenGumbel()+ myrms*Normal(0,1)-55.8*(log10(E)-19) << endl;
    //   for( long i=0; i<N; i++ ) cout << GenGumbel()+ myrms*Normal(0,1) << endl;

    // esto agregado por mi
    // stringstream ss;
    // ss << fixed << setprecision(2) << log10(E);
    // string Eout = ss.str();
    // string Aout = to_string((int)round(A));
    // string mout;
    // if(MODEL == 4) mout = "Epos-LHC";
    // else if(MODEL == 3) mout = "Epos";
    // else if(MODEL == 2) mout = "Sybill";
    // else if(MODEL == 1) mout = "QGSJetII-04";
    // else if(MODEL == 0) mout = "QGSJetII-03";
    // ofstream out("Resultados/" + mout +"/N100000/Xmax_E" + Eout + "_A" + Aout + ".dat");
    for(long i=0; i<N; i++){
        double Xmax = GenGumbel();
        // Eligo los errores
        if(XFLAG == 1){ // Univ
            Xmax += 40*dist_normal(gen);
        }
        if(XFLAG == 2){ // AixNet
            Xmax += 25*dist_normal(gen);
        }
        if(XFLAG == 3){ // FD
            Xmax = resolucion(Xmax,E);
            while(!aceptarEvento(Xmax,E)) Xmax = resolucion(GenGumbel(),E); //aca hago iteraciones hasta aceptar
        }
        Xmaxs[i] = Xmax;
        // out << Xmax << endl;
    }
    // out.close();
}

// #########################################
// ################# Intro #################
void Intro(){
   cout << endl;
   cout << "\t______________________________________________________________" << endl << endl;
   cout << "\t Extraction of Xmax distribution usign Gumbel function (C) v"<< VERSION << endl << endl;   
   cout << "\t Author: Manlio De Domenico" << endl;
   cout << "\t Lab. for Complex Systems, Scuola Superiore di Catania, Italy" << endl;
   cout << "\t Universita' degli Studi di Catania, Italy" << endl;
   cout << "\t Last Update: Jan 2014 (M.Settimo)" << endl << endl;
   cout << "\t Please refers to: "<<endl; 
   cout << "\t M. De Domenico, M. Settimo, S. Riggi, E. Bertin, "<< endl;
   cout << "\t \"Reinterpreting the development of extensive air showers initiated by nuclei and photons\"," << endl;
   cout << "\t JCAP 1307, 050 (2013), arXiv:1305.2331." << endl << endl;
   cout << "\t contacts: manlio.dedomenico@gmail.com, mariangela.settimo@gmail.com" << endl;
   cout << "\t______________________________________________________________" << endl << endl;
}


// ########################################
// ################# Help #################
void Help(char *name){
   cout << endl;
   cout << "\tOutput Xmax of nuclei and photons" << endl << endl;
   cout << "\tUsage: " << name << " <-N#> [<-E#> <-A#> <-m#> -h -v]" << endl << endl;
   cout << "\t\t-N Number of samples to generate" << endl;;
   cout << "\t\t-E Energy (EeV) [1]" << endl;
   cout << "\t\t-A Mass (0 for photon) [1]" << endl;   
   cout << "\t\t-m Models for hadrons (QGSJETII: 0, QGSJETII-04: 1; Sibyll2.1: 2, Epos1.99: 3, Epos-LHC: 4) [2]" << endl;
   cout << "\t\t-S Integer random seed [auto]" << endl;
   cout << "\t\t-V Verbose [No]" << endl;
   cout << "\t\t-X Xtra Sigma [0], 1: UnivSimu, 2: UnivData, 3: FD (20g/cm2)" << endl;
   cout << "\t\t-h help" << endl;
   cout << endl;    
}
// ################# Help #################
// ########################################
