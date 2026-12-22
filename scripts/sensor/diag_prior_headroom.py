"""Calibration cubes only: per noise level, the trained prior's x0 estimate against the Wiener denoiser of the same dataset and simple mixes of the two.
Exploratory, 2026-12-22 (spec wiener-centred-diffusion, section 1). Reads the saved draws of the spatial-baseline spec's part b.

    python scripts/sensor/diag_prior_headroom.py cuda:0 <out.json>
"""
import json
import os
import sys

import numpy as np
import torch

R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0]=[R, R+'/scripts/sensor']
from data_loader.linear_estimate import expand_matrix
from model.posterior_draw import dct_matrix
from model.residual_wrapper import build_residual_model
from model.diffusion_trainer import DiffusionTrainer
import spatial_records as N, queue_phase3cd as Q
dev=torch.device(sys.argv[1]); f=dict(device=dev,dtype=torch.float64)
A=torch.as_tensor(expand_matrix()).to(**f); D=torch.as_tensor(dct_matrix(64)).to(**f)
out={}
for dom in 'FV':
    z=np.load(N.kernel_file(dom,'device1',30,'draws')); x=torch.as_tensor(z['truth']).to(**f)            # [68,64,64,64]
    p=np.load(N.spatial(dom)[1]); idx=torch.as_tensor(p['bins'].astype(int)).to(dev).reshape(-1)
    mu=A@torch.as_tensor(p['mu']).to(**f); S=A@torch.as_tensor(p['C_bins']).to(**f)@A.T
    w,V=torch.linalg.eigh(S); w=w.clamp(min=0)
    ck=torch.load(Q.ckpt(N.UNCOND[dom],100),map_location='cpu',weights_only=False)
    m=build_residual_model(ck['meta']['mode'],int(ck['meta']['base_channels'])); m.load_state_dict(ck['model_state_dict']); m=m.float().to(dev).eval()
    tr=DiffusionTrainer(device=dev,n_timesteps=1000,loss_type='l1',prediction_type='x0',snr_gamma=None)
    dct=lambda a: torch.einsum('kp,bcpq,lq->bckl',D,a,D).reshape(a.shape[0],64,-1)
    idct=lambda c: torch.einsum('kp,bckl,lq->bcpq',D,c.reshape(-1,64,64,64),D)
    rm=lambda a: 50*torch.sqrt(((a-x)**2).mean((1,2,3)))
    g=torch.Generator(device='cpu').manual_seed(7); e=torch.randn(x.shape,generator=g,dtype=torch.float64).to(dev)
    for t in (0,9,19,39,59,99,149,199,299,399,499,599,699,799,899):
        ab=tr.alpha_bars[t].double(); s2=(1-ab)/ab; xt=ab.sqrt()*x+(1-ab).sqrt()*e
        with torch.no_grad():
            net=torch.cat([m(xt[i:i+8].float(),{'sensor':None},torch.full((len(xt[i:i+8]),),t,device=dev,dtype=torch.long)) for i in range(0,68,8)]).double().clamp(-1,1)
        c=dct(xt/ab.sqrt()-mu[None,:,None,None]); k=w/(w+s2)                         # [nb,64]
        c=torch.einsum('kcd,bdk->bck',(V*k[:,None,:]@V.transpose(1,2))[idx],c); wi=(mu[None,:,None,None]+idct(c)).clamp(-1,1)
        # project the network on the 31-band subspace; oracle mixes: one weight per level
        P=A@torch.linalg.pinv(A); pr=torch.einsum('cd,bdhw->bchw',P,net)
        dW,dN=wi-x,pr-x; a=((dW*(dW-dN)).sum()/((dW-dN)**2).sum()).item()
        r=dict(sigma_pct=50*float(s2.sqrt()),net=rm(net),net_proj=rm(pr),wiener=rm(wi),mix=rm(wi+a*(pr-wi)))
        out[f'{dom}_{t}']={q:(v if isinstance(v,float) else float(v.log().mean().exp())) for q,v in r.items()}|dict(weight_net=a,net_wins=int((r['net_proj']<r['wiener']).sum()))
        print(dom,t,{q:round(v,3) for q,v in out[f'{dom}_{t}'].items()},flush=True)
json.dump(out,open(sys.argv[2],'x'),indent=1)
