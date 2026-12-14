#include <stdint.h>
#include <math.h>
static uint64_t mix(uint64_t z){z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);return z^(z>>31);}
static double uni(uint64_t *s){*s+=UINT64_C(0x9e3779b97f4a7c15);return ((mix(*s)>>11)+0.5)*0x1.0p-53;}
static int pick(double u,const double *cdf){int j=0;while(j<5 && u>cdf[j])j++;return j;}
/* L is column-source; jump_cdf is flattened source-major destination CDF. */
void sample(int count,int start_index,int steps,double dt,int average,uint64_t seed,const double *pi_cdf,const double *rates,const double *jump_cdf,const double *f,double *out){
 for(int m=0;m<count;m++){
  uint64_t state=mix(seed^mix((uint64_t)(start_index+m)+UINT64_C(0xa0761d6478bd642f)));
  int s=pick(uni(&state),pi_cdf);double clock=0.0,next=-log(uni(&state))/rates[s];
  for(int k=0;k<steps;k++){
   double edge=average?(k+1)*dt:k*dt,area=0.0;
   while(next<edge){area+=f[s]*(next-clock);clock=next;s=pick(uni(&state),jump_cdf+6*s);next=clock-log(uni(&state))/rates[s];}
   area+=f[s]*(edge-clock);clock=edge;
   out[(long)m*steps+k]=average?area/dt:f[s];
  }
 }
}
