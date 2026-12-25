from freeze import *
T=Path('../TASK_02_PHYSICS')
a=read(T/'CONTACT_ANALYSIS.csv')
orig=read(T/'PARAMETER_SENSITIVITY.csv')
b=read('CASES.csv').merge(a[['trial_id','Y1','Y2','self_s','depth_mm_max','longest5_s']])
b['split']='test';b['example']=0
for k,g in b.groupby('object_id'):
 h=g.query({'005':'Y2==1 and depth_mm_max<3','006':'Y1==1 and Y2==0','009':'self_s>0','013':'Y2==1 and depth_mm_max>5','017':'Y2==1 and longest5_s>=.1'}[k])
 j=h.index[0];b.loc[j,'example']=1
 b.loc[[j,*g.drop(j).index[:3]],'split']='debug'
b.to_csv('SPLIT.csv',index=False)
print(b[b.example==1][['trial_id','stratum','Y1','Y2','self_s','depth_mm_max','longest5_s']])
