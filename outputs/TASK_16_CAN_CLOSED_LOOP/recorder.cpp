// Offline fixture / arm executor. No writes to object state or applied forces.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" int collect(const mjModel* m,mjData* d,int steps,const int* cls,
    int palm,int obj,int oq,int ov,const double* ctrl,double* states,double* signal,
    double* pads,int sample,double* snapshot) {
  double cf[6];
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
    std::memcpy(snapshot+(size_t)n*m->nq,d->qpos,m->nq*sizeof(double));
    if(false){
      std::memcpy(snapshot,d->qpos,m->nq*sizeof(double));
      std::memcpy(snapshot+m->nq,d->qvel,m->nv*sizeof(double));
    }
  }
  for(int i=0;i<mjNWARNING;i++)if(d->warning[i].number)return i+1;
  return 0;
}
