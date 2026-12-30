# Regenerates the five figure PDFs/PNGs from the supplied derived result tables.
# Python 3; pip install numpy pandas matplotlib. No data/model downloads.
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'results/tables'
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
agg=pd.read_csv(DATA/'aggregate_all_six.csv')
raw=pd.read_csv(DATA/'per_run_metrics_with_derived_rates.csv')
ci=pd.read_csv(DATA/'paired_intervals_descriptive.csv')

def gain_global(ds):
 return agg[(agg.dataset==ds)&(agg.method=='refined_full')].gain_mean.iloc[0]*100
def gain_prior(ds):
 return ci[(ci.dataset==ds)&(ci.scope=='All six')&(ci.contrast=='refined_full_minus_proposed_full')].point_pp.iloc[0]
 
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'figure.dpi':150,'savefig.dpi':300,'pdf.fonttype':42})
colors={'INSECT204':'#166c75','IP102':'#b05b2e'}; cprior='#767676'; cref='#166c75'
def save(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
def schem():
 fig,ax=plt.subplots(figsize=(9.6,4.3)); ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
 def box(x,y,w,h,t,fc='#f0f6f7',ec='#166c75',fs=10):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=.10',fc=fc,ec=ec,lw=1.1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.25)
 def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.25,color='#46545b',shrinkA=2,shrinkB=2))
 box(.1,3.0,1.45,.85,'Image\n(development)')
 box(2.0,3.9,2.0,.75,'Global view')
 box(2.0,2.65,2.0,.95,'Frozen detector\n+ 7 crop probes')
 arrow((1.55,3.45),(2,4.26));arrow((1.55,3.4),(2,3.12))
 box(4.5,3.1,2.05,1.4,'Shared frozen classifier\nGlobal + local\nprobabilities');arrow((4,4.27),(4.5,4.0));arrow((4,3.12),(4.5,3.55))
 box(7.03,3.1,2.7,1.4,'Candidate actions\nGlobal · nominal crop\n· equal probability fusion');arrow((6.55,3.8),(7.03,3.8))
 box(.35,.45,3.1,1.65,'router_fit (groups)\nOutcome + fragility heads\nGroup-OOF calibration',fc='#f7f7f7',ec='#777')
 box(4.05,.45,2.75,1.65,'Four tune folds\nChoose risk-penalized policy\nObserved / predicted cap',fc='#fdf3e9',ec='#b05b2e')
 box(7.4,.45,2.35,1.65,'Held tune fold\nApply selected action\nRepeat across 5 folds',fc='#fdf3e9',ec='#b05b2e')
 arrow((3.45,1.27),(4.05,1.27));arrow((6.8,1.27),(7.4,1.27));arrow((8.35,3.1),(8.35,2.1))
 ax.text(5,.08,'No test inference; all valid distinct views are computed before routing.',ha='center',fontsize=9,color='#444')
 save(fig,'Figure_1_Workflow')
schem()
fig,axs=plt.subplots(1,2,figsize=(9,3.25),sharey=True)
for ax,contrast,title in zip(axs,['refined_full_minus_global','refined_full_minus_proposed_full'],['Refined − global','Refined − earlier router']):
 for yy,ds in enumerate(['IP102','INSECT204']):
  r=ci[(ci.dataset==ds)&(ci.scope=='All six')&(ci.contrast==contrast)].iloc[0]
  ax.errorbar(r.point_pp,yy,xerr=[[r.point_pp-r.lo_pp],[r.hi_pp-r.point_pp]],fmt='o',color=colors[ds],capsize=4,lw=2,ms=6)
  ax.text(r.point_pp,yy+.20,f'{r.point_pp:+.3f}',ha='center',fontsize=9)
 ax.axvline(0,color='#555',lw=1);ax.set_title(title,weight='bold');ax.set_xlabel('Top-1 difference (pp)');ax.set_yticks([0,1],['IP102','INSECT204']);ax.set_ylim(-.45,1.5);ax.grid(axis='x',alpha=.2)
 if contrast.endswith('proposed_full'):
  ax.axvline(.1,color='#b05b2e',ls='--',lw=1.1);ax.set_xlim(-.075,.19);ax.text(.103,-.31,'0.10 pp',fontsize=8,color='#b05b2e')
 else:ax.set_xlim(-.06,.9)
fig.tight_layout();save(fig,'Figure_3_Paired_Effects')
fig,axs=plt.subplots(1,3,figsize=(10,3.45))
for ax,metric,title in zip(axs,['corruption_rate','conditional_corruption','intervention_rate'],['Marginal corruption','Corruption among routed','Intervention rate']):
 for k,ds in enumerate(['INSECT204','IP102']):
  for j,method in enumerate(['proposed_full','refined_full']):
   q=agg[(agg.dataset==ds)&(agg.method==method)].iloc[0];y=100*q[metric];x=k+(j-.5)*.34
   ax.bar(x,y,.31,color=[cprior,cref][j],label=['Earlier router','Refined'][j] if k==0 else None)
   ax.text(x,y+(.025 if metric=='corruption_rate' else .6),f'{y:.2f}',ha='center',fontsize=8)
 ax.set_xticks([0,1],['INSECT204','IP102'],fontsize=9);ax.set_ylabel('%');ax.set_title(title,fontsize=10,weight='bold');ax.grid(axis='y',alpha=.18)
 if metric=='corruption_rate':ax.axhline(.5,color='#b05b2e',ls='--',lw=1.1);ax.set_ylim(0,.62)
 else:ax.set_ylim(0,25 if metric=='conditional_corruption' else 16)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.02));fig.tight_layout(rect=(0,.08,1,1));save(fig,'Figure_5_Risk_Tradeoffs')
fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
tags=[f'{m}_seed{s}' for m in ['effnetb2','resnet50'] for s in [42,123,2026]]
for ax,ds in zip(axs,['INSECT204','IP102']):
 for j,method in enumerate(['proposed_full','refined_full']):
  q=raw[(raw.dataset==ds)&(raw.method==method)].set_index('run').loc[tags];ax.scatter(np.arange(6)+(j-.5)*.15,q.gain*100,c=[cprior,cref][j],s=35,marker=['o','D'][j],label=['Earlier router','Refined'][j])
 ax.axhline(0,color='#555',lw=1);ax.axvline(2.5,color='#aaa',lw=.8);ax.set_xticks(range(6),['42','123','2026','42','123','2026']);ax.set_title(ds,weight='bold');ax.set_xlabel('EfficientNet-B2             ResNet-50\nTraining seed');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Top-1 gain over global (pp)');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.01));fig.tight_layout(rect=(0,.09,1,1));save(fig,'Figure_6_Seed_Gains')
fig,ax=plt.subplots(figsize=(10,4));ax.axis('off');ax.set(xlim=(0,10),ylim=(0,4))
ax.text(.15,3.65,'When local views help and hurt insect recognition',fontsize=16,weight='bold',color='#183b40')
for x,y,w,h,t,fc in [(.15,1.05,2.85,2.0,'Two datasets\n2 backbones × 3 seeds each\n\nGlobal + 7 local probes\nGroup-separated learning','#edf5f5'),(3.6,1.05,2.6,2.0,'Risk-penalized routing\n\nCorrection − corruption\n− fragility\nFallback to global','#edf5f5'),(6.8,1.05,3.05,2.0,f'Top-1 gain vs global\nINSECT204  {gain_global("INSECT204"):+.3f} pp\nIP102  {gain_global("IP102"):+.3f} pp\n\nIncrement vs earlier router\n{gain_prior("INSECT204"):+.3f} / {gain_prior("IP102"):+.3f} pp','#faf1e7')]:
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.1',fc=fc,ec='#879a9c'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=11,linespacing=1.35)
for x in [3.03,6.23]:ax.annotate('',xy=(x+.53,2.05),xytext=(x,2.05),arrowprops=dict(arrowstyle='-|>',lw=1.5,color='#576669'))
ax.text(5,.55,'Predeclared INSECT204 improvement criterion not met.',ha='center',fontsize=12,weight='bold',color='#9a4f27')
ax.text(5,.19,'Development evidence only • historical test excluded • no independent validation',ha='center',fontsize=10,color='#444')
save(fig,'Graphical_Abstract')
