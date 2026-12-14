/* Standalone exactness check of ternary.c against a scalar reference (any ISA, any thread count).
 * Used by tests/test_components.py to test the ARM NEON paths on x86 via a cross-compiler + qemu. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
void ternary_linear(const float *x, int M, int K, int Kp, const uint8_t *wp, int N, float wscale,
                    const float *bias, float *y, int8_t *q, const float *norm_w, float eps, float *xs,
                    int32_t *qsum, float *oscale, int nthreads);
int ternary_block_size(void); int ternary_simd_level(void); int ternary_has_openmp(void);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float frand(void){return (float)rand()/RAND_MAX*2.f-1.f;}
int check(int M,int K,int N,int use_norm,int nt){
  int BLK=ternary_block_size(), CB=BLK/4, Kp=(K+BLK-1)/BLK*BLK;
  int8_t *w=malloc((size_t)N*Kp); uint8_t *wp=calloc((size_t)N*Kp/4,1);
  for(int n=0;n<N;n++) for(int k=0;k<Kp;k++){ w[(size_t)n*Kp+k]= k<K ? (rand()%3)-1 : 0; }
  for(int n=0;n<N;n++) for(int b=0;b<Kp/BLK;b++) for(int i=0;i<4;i++) for(int j=0;j<CB;j++){
     int c=w[(size_t)n*Kp+b*BLK+i*CB+j]+1; wp[(size_t)n*Kp/4+b*CB+j]|=c<<(2*i);}
  float *x=malloc(sizeof(float)*M*K),*nw=malloc(sizeof(float)*K),*bias=malloc(sizeof(float)*N);
  for(int i=0;i<M*K;i++) x[i]=frand()*3;
  for(int k=0;k<K;k++) nw[k]=0.5f+frand()*0.4f;
  for(int n=0;n<N;n++) bias[n]=frand();
  float *y=malloc(sizeof(float)*M*N),*xs=malloc(sizeof(float)*M*K),*os=malloc(sizeof(float)*M); int8_t*q=malloc((size_t)M*Kp); int32_t*qs=malloc(4*M);
  float wscale=0.37f, eps=1e-6f;
  ternary_linear(x,M,K,Kp,wp,N,wscale,bias,y,q,use_norm?nw:NULL,eps,xs,qs,os,nt);
  double maxerr=0; int8_t *qr=malloc(Kp); float *xr=malloc(sizeof(float)*K);
  for(int m=0;m<M;m++){
    const float*xm=x+(size_t)m*K;
    if(use_norm){double ss=0; for(int k=0;k<K;k++) ss+=xm[k]*xm[k]; float r=1.f/sqrtf((float)(ss/K)+eps); for(int k=0;k<K;k++) xr[k]=xm[k]*r*nw[k];}
    else memcpy(xr,xm,sizeof(float)*K);
    float amax=1e-5f; for(int k=0;k<K;k++) if(fabsf(xr[k])>amax) amax=fabsf(xr[k]);
    float s=127.f/amax;
    for(int k=0;k<K;k++){float r=nearbyintf(xr[k]*s); if(r>127)r=127; if(r<-128)r=-128; qr[k]=(int8_t)r;}
    for(int n=0;n<N;n++){ long acc=0; for(int k=0;k<K;k++) acc+=qr[k]*w[(size_t)n*Kp+k];
      float ref=acc*(wscale/s)+bias[n]; double e=fabs(ref-y[(size_t)m*N+n])/(1+fabs(ref)); if(e>maxerr)maxerr=e;}
  }
  printf("M=%d K=%d N=%d norm=%d nt=%d maxrelerr=%.2e %s\n",M,K,N,use_norm,nt,maxerr, maxerr<2e-3?"OK":"FAIL");
  return maxerr<2e-3;
}
int main(int argc,char**argv){
  srand(1); int ok=1;
  printf("simd=%d blk=%d omp=%d\n",ternary_simd_level(),ternary_block_size(),ternary_has_openmp());
  int sh[][3]={{1,128,384},{1,100,7},{3,300,5},{4,256,10},{7,512,33},{64,512,1408},{5,2048,96}};
  for(int i=0;i<7;i++) for(int nm=0;nm<2;nm++) ok&=check(sh[i][0],sh[i][1],sh[i][2],nm,1);
  ok&=check(64,512,1408,1,4); ok&=check(1,2048,5632,1,4); ok&=check(9,1024,511,0,3);
  return ok?0:1;
}
