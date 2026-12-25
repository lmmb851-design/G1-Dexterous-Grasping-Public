// Offline fixture / arm executor. No writes to object state or applied forces.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
static const int* zones=nullptr;
static double* extra=nullptr;
static int nz=0;
extern "C" void area_target(const int* a, double* b, int c){zones=a;extra=b;nz=c;}

extern "C" int collect(const mjModel* m,mjData* d,int steps,const int* cls,
    int palm,int obj,int oq,int ov,const double* ctrl,double* states,double* signal,
    double* pads,int sample,double* snapshot) {
  double cf[6]; std::vector<double> ja(3*m->nv),jb(3*m->nv);
  for(int n=0;n<steps;n++){
    const double* u=ctrl+n*m->nu;
    for(int i=0;i<m->nu;i++){
      d->ctrl[i]=u[i];
      if(i>=6){
        int j=m->actuator_trnid[2*i];
        d->ctrl[i]+=d->qfrc_bias[m->jnt_dofadr[j]]/m->actuator_gainprm[i*mjNGAIN];
      }
    }
    double* s=states+25*n;
    std::memcpy(s,d->qpos+oq,7*sizeof(double));
    std::memcpy(s+7,d->qvel+ov,6*sizeof(double));
    mj_step(m,d);
    std::memcpy(s+13,d->xpos+3*palm,3*sizeof(double));
    std::memcpy(s+16,d->xmat+9*palm,9*sizeof(double));
    double* b=signal+n*20;
    for(int c=0;c<d->ncon;c++){
      const auto& con=d->contact[c];
      if(con.efc_address<0)continue;
      int g=con.geom[0],h=con.geom[1],sign=1;
      if(cls[g]==7){std::swap(g,h);sign=-1;}
      int x=cls[g],y=cls[h];
      mj_contactForce(m,d,c,cf);
      double fn=cf[0],vz=sign*(cf[0]*con.frame[2]+cf[1]*con.frame[5]+cf[2]*con.frame[8]);
      if(y==7 && x>=0 && x<7){
        b[x]+=fn;
        if(x==0)continue;
        if(extra && zones[g]>=0){
          double* q=extra+4*(n*nz+zones[g]);
          q[0]+=fn; q[1]+=vz;
          mj_jac(m,d,ja.data(),nullptr,con.pos,m->geom_bodyid[g]);
          mj_jac(m,d,jb.data(),nullptr,con.pos,m->geom_bodyid[h]);
          double v[3]={0,0,0};
          for(int a=0;a<3;a++)for(int j=0;j<m->nv;j++)v[a]+=(jb[a*m->nv+j]-ja[a*m->nv+j])*d->qvel[j];
          double n0=v[0]*con.frame[0]+v[1]*con.frame[1]+v[2]*con.frame[2];
          q[2]+=fn*std::sqrt(std::max(0.,v[0]*v[0]+v[1]*v[1]+v[2]*v[2]-n0*n0));
          q[3]+=(fn>.01);
        }
        b[8]=std::max(b[8],std::max(0.,-1000*con.dist));
        b[9]+=vz;
        b[10]+=fn;
        if(x>=2 && cls[m->ngeom+g] && fn>.01){
          double* p=pads+(n*5+x-2)*4;
          p[0]+=fn;
          const double* R=d->xmat+9*obj;
          for(int i=0;i<3;i++){
            double rel=0.;
            for(int j=0;j<3;j++)rel+=R[3*j+i]*(con.pos[j]-d->xpos[3*obj+j]);
            p[1+i]+=fn*rel;
          }
        }
      }else{
        b[7]+=fn;
        if(x>0 && x<7 && y>0 && y<7)b[11]+=fn;
        if(y==7 && x==-2)b[12]+=fn;
        if(fn>.01 && b[13]==0){b[13]=g+1;b[14]=h+1;}
      }
    }
    if(n==sample){
      std::memcpy(snapshot,d->qpos,m->nq*sizeof(double));
      std::memcpy(snapshot+m->nq,d->qvel,m->nv*sizeof(double));
    }
  }
  for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)return i+1;
  return 0;
}
