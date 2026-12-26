"""Where do shots miss, and is it a fixed error or scatter? 300 kicks each from 6, 9, 12 and 16 m straight in front.

    python scripts/check_aim.py logs/my_run/best.pt      # needs assets/motion/runup.npz
"""
import sys, math, torch, numpy as np, genesis as gs
gs.init(backend=gs.gpu, precision="32", logging_level="error", performance_mode=True, seed=5)
from g1fk.env import FreeKickEnv, fast_ops
from g1fk.policy import load_actor
from g1fk import core
N=1200
env=FreeKickEnv(N,dict(style="assets/motion/runup.npz",runup=True,full_share=1.0,level=1.0,loft=1.0),dict(randomizable=False),fast_ops); env.auto_reset=False
actor=load_actor(sys.argv[1],env); D=gs.device; ids=torch.arange(N,device=D)
dist=torch.tensor([6.,9.,12.,16.],device=D).repeat_interleave(N//4); ang=torch.zeros(N,device=D)
with torch.inference_mode():
    env._reset(ids,spot=torch.stack((dist,ang),-1)); env._refresh(); obs=env.get_observations()
    q0=torch.cat((env.q.clone(),env.base_pos.clone()),-1)
    lau=torch.zeros(N,3,device=D); spin=torch.zeros(N,3,device=D); got=torch.zeros(N,dtype=torch.bool,device=D); stp=torch.zeros(N,device=D)
    plan=torch.zeros(N,2,device=D)
    for i in range(env.max_episode_length):
        obs=env.step(actor(obs))[0]
        s=env.shot_done&~got
        if s.any():
            lau[s]=env.ball_vel[s]; spin[s]=env.ball.get_ang()[s]; stp[s]=i; got|=s
T,C=env.target.cpu().numpy(),env.cross_yz.cpu().numpy(); L=lau.cpu().numpy(); S=spin.cpu().numpy(); dd=dist.cpu().numpy(); ok=(env.resolved&~env.bounced&got).cpu().numpy()&(C[:,1]>0)
hi=env.high.cpu().numpy(); q=q0.cpu().numpy(); st=stp.cpu().numpy()
print('contact step spread',np.percentile(st,[1,50,99]))
for d in (6,9,12,16):
    m=(dd==d)&ok; 
    if m.sum()<30: print(d,'too few',m.sum()); continue
    y,z,ty,tz=C[m,0],C[m,1],T[m,0],T[m,1]
    out=[]
    for side in (-1,1):
        k=np.sign(ty)==side
        A=np.stack((np.ones(k.sum()),ty[k],tz[k]),-1)
        cy,*_=np.linalg.lstsq(A,y[k],rcond=None); cz,*_=np.linalg.lstsq(A,z[k],rcond=None)
        ry,rz=y[k]-A@cy,z[k]-A@cz
        out.append(f"side {side:+d} n{k.sum()} bias y {np.mean(y[k]-ty[k]):+.2f} z {np.mean(z[k]-tz[k]):+.2f} | slope y/ty {cy[1]:.2f} z/tz {cz[2]:.2f} | leftover y {ry.std():.2f} z {rz.std():.2f}")
        X=q[m][k]; X=np.concatenate(((X-X.mean(0))/(X.std(0)+1e-6),A),-1); by,*_=np.linalg.lstsq(X,y[k],rcond=1e-6); bz,*_=np.linalg.lstsq(X,z[k],rcond=1e-6)
        out.append(f"   explained by the start pose: y {1-(y[k]-X@by).var()/ry.var():.2f} z {1-(z[k]-X@bz).var()/rz.var():.2f}")
    print(d,'m'); print('\n'.join(out))
    v=np.linalg.norm(L[m],axis=1); print('  speed',v.mean().round(1),'+-',v.std().round(2),' elevation deg',np.degrees(np.arcsin(L[m,2]/v)).std().round(1))
