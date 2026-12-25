def apply(m,mode,g):
 if mode=='F0':return
 assert mode=='F1'
 # Only closing torque limit. Retain available opening effort.
 m.jnt_actfrcrange[m.actuator_trnid[:6,0],1]=[.45,.32,.65,.65,.65,.65]
