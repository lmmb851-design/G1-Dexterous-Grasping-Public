from generate import *
if __name__=='__main__':
 jobs,_,_=manifest()
 ids=[*range(0,100,6),1,2,3]
 keep={f'{k}_{i:03}_{[0,3,5,8,10][n%5]}' for k in meta for n,i in enumerate(ids)}
 assert len(keep)==100
 batch('numeric',[(u,m,g,*rest) for u,m,_,*rest in jobs if u in keep for g in ['P1','P2']])
