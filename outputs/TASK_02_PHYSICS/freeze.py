from pathlib import Path
import pandas as pd, numpy as np,hashlib,json
S=Path('../TASK_01_FEASIBILITY')
def read(x):return pd.read_csv(x,dtype={'object_id':str},float_precision='round_trip')
def raw():
 return read(S/'GRASP_RESULTS.csv').merge(read(S/'TABLES/review.csv').drop(columns='executed'),on='trial_id',validate='1:1')
if __name__=='__main__':
 a=raw();a=a[a.executed==1].copy()
 a['stratum']=np.select([a.controlled_place==1,a.transport_success==1,a.lift_success==1,a.grasp_success==1],['controlled','placement','transport','lift'],default='opposition')
 a.loc[a.controlled_place.eq(1)&a.sample_peak_depth_mm.gt(5),'stratum']='deep_controlled'
 a.loc[a.stratum.eq('placement')&a.place_success.eq(1),'stratum']='late_release'
 a['rank_key']=a.trial_id.map(lambda x:hashlib.sha256(('TASK02-'+x).encode()).hexdigest())
 a.sort_values('rank_key',inplace=True)
 a['turn']=a.groupby(['object_id','stratum']).cumcount()
 cases=a.sort_values(['turn','rank_key']).groupby('object_id').head(20)
 assert len(cases)==100
 print(pd.crosstab(cases.object_id,cases.stratum).to_string())
 cases[['trial_id','object_id','stratum','turn','rank_key','random_seed','initial_hash','position_perturbation','sample_peak_depth_mm','failure_reason']].to_csv('CASES.csv',index=False)
 rows=[]
 for k,g in a[a.mm.eq(0)].groupby('object_id'):
  for j,i in enumerate([0,2,4,6,7]):
   match=g[g.candidate_id==i].copy()
   match['dist']=(match.scene_id-j)%5
   p=match.sort_values('dist').iloc[0]
   rows.append([k,p.scene_id,i,p.trial_id])
 pd.DataFrame(rows,columns=['object_id','scene_id','candidate_id','parent']).to_csv('CANDIDATES.csv',index=False)
