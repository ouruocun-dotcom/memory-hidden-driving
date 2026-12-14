"""Redraw Fig. 2 from archived scatter values with legends outside the data."""
from pathlib import Path
import json,numpy as np,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'base_code'
pts=json.loads((BASE/'output/network_scatter.json').read_text());g=np.array([p['Gamma'] for p in pts]);phi=np.array([p['phase'] for p in pts]);nu=np.array([p['nu'] for p in pts]);gg=np.linspace(0,max(g)*1.02,200)
fig,axs=plt.subplots(1,2,figsize=(8,3.8))
for ax,vals,title,color in zip(axs,[phi,nu],['(a) Correlation zeros','(b) Grid total variation'],['#2a78d6','#1baf7a']):
 ax.scatter(g,vals,s=9,color=color,alpha=.6,label='Random networks');ax.set(xlabel=r'$\Gamma$',title=title);ax.grid(alpha=.2)
axs[0].plot(gg,gg,'k--',linewidth=1,label=r'Bound $\varphi\leq\Gamma$');axs[0].set_ylabel(r'Oscillation/decay ratio $\varphi$')
axs[1].plot(gg,np.sqrt(1+gg**2)-1,'k--',linewidth=1,label=r'Envelope $\nu\leq\sqrt{1+\Gamma^2}-1$');axs[1].set_yscale('symlog',linthresh=1e-3);axs[1].set_ylim(0,None);axs[1].set_ylabel(r'Grid excess $\nu_{\rm grid}$')
for ax in axs:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=8,frameon=False)
fig.tight_layout(rect=(0,.08,1,1));(ROOT/'figures').mkdir(exist_ok=True)
fig.savefig(ROOT/'figures/fig2_channels.pdf');fig.savefig(ROOT/'figures/fig2_channels.png',dpi=180)
