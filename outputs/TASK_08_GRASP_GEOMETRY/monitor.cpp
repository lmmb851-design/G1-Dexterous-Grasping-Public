// Offline MuJoCo state monitor. The only control writes are to d->ctrl.
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstring>
#include <algorithm>
extern "C" int collect(const mjModel* m, mjData* d, const int* cls, int sub, const double* ctrl,
                       double* states, double* sig, double* pergeom,double* extra,double* fingers,double* geometry) {
  double f[6];
  const int object=mj_name2id(m,mjOBJ_BODY,"target");
  for (int t=0;t<5200*sub;t++,sig+=32) {
    const int i=t/sub;
    if(t%sub==0){
      for(int j=0;j<6;j++) d->ctrl[j]=ctrl[i*13+j];
      for(int j=0;j<7;j++) d->ctrl[6+j]=ctrl[i*13+6+j]+d->qfrc_bias[j]/m->actuator_gainprm[mjNGAIN*(6+j)];
    }
    double* s=states+43*t;
    std::memcpy(s,d->qpos,25*sizeof(double));
    std::memcpy(s+25,d->qvel+18,6*sizeof(double));
    double* e=extra+40*t;
    mj_step(m,d);
    for(int u=0;u<6;u++){
      int j=m->actuator_trnid[2*u],v=m->jnt_dofadr[j];
      e[u]=d->qfrc_actuator[v];
      e[6+u]=d->qfrc_constraint[v];
      e[12+u]=d->actuator_force[u];
      e[18+u]=d->qfrc_passive[v]-d->qfrc_bias[v];
    }
    int palm=cls[m->ngeom];
    // Geometry summaries align with contact forces and kinematics evaluated by mj_step.
    double* geo=geometry+t*80;
    for(int l=0;l<3;l++){
      geo[1+l]=d->xipos[3*object+l];
      geo[4+l]=d->xpos[3*palm+l]-geo[1+l];
    }
    std::memcpy(s+31,d->xpos+3*palm,3*sizeof(double));
    std::memcpy(s+34,d->xmat+9*palm,9*sizeof(double));
    for (int j=0;j<d->ncon;j++){
      auto& c=d->contact[j];
      if(c.efc_address<0)continue;
      int g=c.geom[0],h=c.geom[1],sign=1;
      if(cls[g]==7){std::swap(g,h);sign=-1;}
      const int x=cls[g], y=cls[h];
      mj_contactForce(m,d,j,f);
      const double fn=f[0],dep=std::max(0.,-c.dist*1000);
      double vz=sign*(f[0]*c.frame[2]+f[1]*c.frame[5]+f[2]*c.frame[8]);
      if (y==7) sig[15]+=vz;
      if (y==7 && x>=0 && x<7){
        sig[x]+=fn;
        if (x==0){geo[0]+=vz;continue;}
        double* dg=geo+8+(x-1)*10;
        if(fn>.01){
          dg[0]+=1;
          dg[1]+=fn;
          for(int l=0;l<3;l++){
            dg[2+l]+=sign*fn*c.frame[l];
            dg[6+l]+=fn*(c.pos[l]-geo[1+l]);
          }
          dg[5]+=vz-sign*fn*c.frame[2];
          dg[9]+=std::hypot(f[1],f[2]);
          const char* name=mj_id2name(m,mjOBJ_GEOM,g);
          if(cls[m->ngeom+1+g]){geo[68]+=1;geo[69]+=fn;}
          if(strstr(name,"_distal_")){geo[70]+=1;geo[71]+=fn;}
          if(x==1){geo[72]+=1;geo[73]+=fn;}
          if(!cls[m->ngeom+1+g] && x!=1){geo[74]+=1;geo[75]+=fn;}
        }
        // Per digit: count, normal force, tangential magnitude, vertical force,
        // and normal-weighted contact centroid in world coordinates.
        double* z=fingers+(t*6+x-1)*7;
        if(fn>.01){
          z[0]+=1; z[1]+=fn; z[2]+=std::hypot(f[1],f[2]); z[3]+=vz;
          for(int l=0;l<3;l++) z[4+l]+=fn*c.pos[l];
        }
        double ft=std::hypot(f[1],f[2]);
        if(strstr(mj_id2name(m,mjOBJ_GEOM,g),"_proximal_")) e[24]+=fn;
        if(dep>sig[8]){
          for(int l=0;l<3;l++) e[25+l]=c.pos[l];
          e[28]=g;
        }
        sig[8]=std::max(sig[8],dep);
        sig[9]+=ft;sig[10]+=vz;sig[11]+=fn;
        bool pad=cls[m->ngeom+1+g];
        sig[pad?12:(x==1?14:13)]+=fn;
        sig[22]=std::max(sig[22],fn);
        sig[23]=std::max(sig[23],ft);
        sig[24]+=sign*f[0]*c.frame[2];
        sig[25]=std::max(sig[25],pad?dep:0.);
        sig[26]=std::max(sig[26],!pad && x!=1?dep:0.);
        sig[27]=std::max(sig[27],x==1?dep:0.);
        double* a=pergeom+g*6;
        a[0]=std::max(a[0],dep); a[1]+=fn*m->opt.timestep; a[2]+=ft*m->opt.timestep;
        a[3]=std::max(a[3],fn);a[4]+=vz*m->opt.timestep;
        if(t>=2840*sub && t<3280*sub)a[5]+=vz*m->opt.timestep;
      }else{
        sig[7]+=fn;
        if(y==7 && x==-2){sig[16]+=fn;sig[28]=std::max(sig[28],dep);sig[29]+=vz;}
        if(x>0 && x<=6 && y>0 && y<=6) sig[17]+=fn;
        if((x==0 && y>0 && y<=6)||(y==0 && x>0 && x<=6)) sig[18]+=fn;
        if(fn>.01 && sig[30]==0){sig[30]=g+1;sig[31]=h+1;}
      }
    }
    for(int j=0;j<std::max(1,d->nisland);j++){
      int n=d->solver_niter[j];
      sig[19]=std::max(sig[19],double(n));
      if(n>0 && n<=mjNSOLVER){
        const auto &st=d->solver[j*mjNSOLVER+n-1];
        sig[20]=std::max(sig[20],st.gradient);
        int ns=0;
        for(int h=n-1;h>=0;--h){
          auto& it=d->solver[j*mjNSOLVER+h];
          if(it.gradient!=0 || it.neval || it.lineslope!=0 || it.nupdate)break;
          ns++;
        }
        e[29]++;
        if(ns>=m->opt.noslip_iterations && st.improvement>=m->opt.noslip_tolerance)e[30]++;
        if(n>ns){
          auto& nt=d->solver[j*mjNSOLVER+n-ns-1];
          if(nt.gradient>=m->opt.tolerance && nt.improvement>=m->opt.tolerance)e[31]++;
        }
        if(ns)e[32]=std::max(e[32],st.improvement);
        sig[21]=std::max(sig[21],st.improvement);
      }
    }
  }
  for(int i=0;i<mjNWARNING;i++) if(d->warning[i].number)return i+1;
  return 0;
}
