from pathlib import Path
import json, zipfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parent.parent
F=ROOT/'figures'
S=ROOT/'results/tables'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=350,bbox_inches='tight',pad_inches=.07,facecolor='white')
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.07,facecolor='white')
 plt.close(fig)
roles=['Backbone train','Checkpoint validation','Router fit','Router tune','Quarantine','Historical / provisional test']
counts=[[55707,7991,7947,7946,12750,12291],[30640,4390,4375,4374,14418,17025]]
fig,axes=plt.subplots(1,2,figsize=(7.8,3.15),sharey=True,layout='constrained')
for ax,ds,nums in zip(axes,['INSECT204','IP102'],counts):
 y=np.arange(6);ax.barh(y,nums,color=['#337f90']*4+['#a6a6a6']*2)
 ax.set_title(ds+' (N = '+f'{sum(nums):,}'+')',fontweight='bold');ax.set_yticks(y,roles);ax.set_xlim(0,max(nums)*1.24)
 for y,v in enumerate(nums):ax.text(v+max(nums)*.022,y,f'{v:,}',va='center',fontsize=8.5)
 ax.set_xlabel('Images');ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
axes[0].invert_yaxis()
fig.legend(handles=[Rectangle((0,0),1,1,color='#337f90',label='Active development roles'),Rectangle((0,0),1,1,color='#a6a6a6',label='Excluded from development')],loc='outside lower center',ncol=2,frameon=False)
save(fig,'Figure_2_Role_Allocation')
labels={'global':'Global','crop_only_fallback':'Crop only + fallback','equal_fusion':'Equal fusion','max_probability':'Maximum probability','weighted_fusion_unconstrained':'Weighted fusion','weighted_fusion_cap':'Weighted fusion (cap)','det_confidence_unconstrained':'Detector confidence','det_confidence_cap':'Detector confidence (cap)','multiview_mean':'Uniform multiview mean','learned_multiview':'Learned convex multiview','multiview_mean_confidence_gate_unconstrained':'Mean multiview gate','multiview_mean_confidence_gate_cap':'Mean multiview gate (cap)','learned_multiview_confidence_gate_unconstrained':'Learned multiview gate','learned_multiview_confidence_gate_cap':'Learned multiview gate (cap)','proposed_full':'Earlier router','proposed_no_variance':'Earlier: no variance','proposed_no_risk':'Earlier: no predicted risk','nominal_three_outcome':'Nominal outcome','matched_direct_correctness':'Matched direct correctness','matched_signed_gain_ridge':'Matched signed-gain ridge','refined_full':'Refined router','refined_no_extra_risk':'Refined: no extra risk','refined_no_fragility_penalty':'Refined: no fragility','refined_nominal_only':'Refined: nominal only'}
a=pd.read_csv(S/'aggregate_all_six.csv').set_index(['dataset','method'])
g=np.array([[100*a.loc[(d,m),'gain_mean'] for d in ['INSECT204','IP102']] for m in labels])
cap=np.array([[a.loc[(d,m),'cap_runs'] for d in ['INSECT204','IP102']] for m in labels])
assert g.shape==(24,2) and np.isfinite(g).all()
fig,ax=plt.subplots(figsize=(7.1,7.8),layout='constrained')
im=ax.imshow(g,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=min(-.01,g.min()),vcenter=0,vmax=max(.01,g.max())))
ax.set_xticks([0,1],['INSECT204','IP102']);ax.xaxis.tick_top()
ax.set_yticks(range(24),list(labels.values()));ax.tick_params(length=0)
for i in range(24):
 for j in range(2):
  col=im.cmap(im.norm(g[i,j]));lum=sum(x*y for x,y in zip(col[:3],[.299,.587,.114]))
  ax.text(j,i,f'{g[i,j]:+.3f} pp   ({int(cap[i,j])}/6)',ha='center',va='center',fontsize=8,color='white' if lum<.5 else '#15232e',fontweight='bold' if i in (14,20) else 'normal')
for y in [13.5,19.5]:ax.axhline(y,color='#333333',lw=1)
for i in [14,20]:
 for j in range(2):ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,edgecolor='#182c39',lw=1.2))
cbar=fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.86,pad=.025,aspect=30)
cbar.set_label('Mean top-1 difference from global (pp)')
save(fig,'Figure_4_All_Policies')
df=pd.read_csv(ROOT/'results/figure_data/Figure_7_fold_counts.csv')
assert len(df)==60 and not df.duplicated(['dataset','run','fold']).any()
assert np.allclose(df.rate,df.corruptions/df.n)
assert dict(df.assign(viol=df.rate>.005).groupby('dataset').viol.sum())=={'INSECT204':12,'IP102':9}
order=['effnetb2_seed42','effnetb2_seed123','effnetb2_seed2026','resnet50_seed42','resnet50_seed123','resnet50_seed2026']
labels2=['EffNet-B2 42','EffNet-B2 123','EffNet-B2 2026','ResNet-50 42','ResNet-50 123','ResNet-50 2026']
fig,axes=plt.subplots(1,2,figsize=(7.6,3.25),sharey=True,layout='constrained')
for ax,ds in zip(axes,['INSECT204','IP102']):
 p=df[df.dataset==ds].pivot(index='run',columns='fold',values='rate').reindex(order).values*100
 ax.imshow(p>.5,cmap=matplotlib.colors.ListedColormap(['#deeee9','#f6d9ba']),vmin=0,vmax=1,aspect='auto')
 ax.set_xticks(range(5),[str(i+1) for i in range(5)]);ax.set_yticks(range(6),labels2);ax.set_xlabel('Held fold');ax.tick_params(length=0)
 ax.set_title(f'{ds}: {(p>.5).sum()}/30 above cap',fontweight='bold',fontsize=10)
 for i in range(6):
  for j in range(5):ax.text(j,i,f'{p[i,j]:.4f}',ha='center',va='center',fontsize=7.3,fontweight='bold' if p[i,j]>.5 else 'normal')
 for x in np.arange(-.5,5,.999999):ax.axvline(x,color='white',lw=1)
 for y in np.arange(-.5,6,.999999):ax.axhline(y,color='white',lw=1)
fig.legend(handles=[Rectangle((0,0),1,1,color='#deeee9',label='≤ 0.5%'),Rectangle((0,0),1,1,color='#f6d9ba',label='> 0.5%')],loc='outside lower center',ncol=2,frameon=False)
save(fig,'Figure_7_Held_Fold_Corruption')
