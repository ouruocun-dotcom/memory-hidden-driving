from pathlib import Path
import json,csv,numpy as np,matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];r=json.loads((ROOT/'results/production_measurement_summary.json').read_text());fig,axs=plt.subplots(2,2,figsize=(9,6.1));diagnostics=[]
for col,avg in enumerate([False,True]):
 cells=[next(x for x in r if x['dt']==dt and bool(x['exposure'])==avg and x['noise']==noise) for noise in [0.,.3] for dt in [.001,.01,.1]]
 for row,key in enumerate(['positive','proxy_target_coverage']):
  a=np.array([x[key]['rate'] for x in cells]).reshape(2,3);vmin=0 if row==0 else .9;im=axs[row,col].imshow(a,vmin=vmin,vmax=1,cmap='viridis' if row==0 else 'Blues',aspect='auto')
  for iy in range(2):
   for ix in range(3):axs[row,col].text(ix,iy,f'{100*a[iy,ix]:.1f}%',ha='center',va='center',color='white' if (row==0 and a[iy,ix]<.5) or (row==1 and a[iy,ix]>.97) else 'black',fontsize=11)
  axs[row,col].set(xticks=range(3),xticklabels=['1','10','100'],yticks=range(2),yticklabels=['0','0.3'],xlabel='Sampling interval (ms)',ylabel='Noise SD (readout units)',title=('Instantaneous' if not avg else 'Full-bin exposure')+'\n'+('Positive bound probability' if row==0 else 'Coverage of selected-lag proxy'))
  fig.colorbar(im,ax=axs[row,col],fraction=.045,pad=.03)
fig.tight_layout();(ROOT/'figures').mkdir(exist_ok=True)
fig.savefig(ROOT/'figures/measurement_window.png',dpi=180);fig.savefig(ROOT/'figures/measurement_window.pdf');plt.close(fig)
for x in r:
 z=np.load(ROOT/'results'/x['npz']);a=z['statistics'];v=z['test_sufficient'];m=v[:,:,0];e=v[:,:,2];mm=m.mean(1);ee=e.mean(1);vm=np.sum((m-mm[:,None])**2,axis=1)/74;ce=np.sum((m-mm[:,None])*(e-ee[:,None]),axis=1)/74;pred=(vm-ce)/75;err=a[:,2]-z['true_covariance'];diagnostics.append(dict(dt=x['dt'],exposure=x['exposure'],noise=x['noise'],mean_covariance_error=float(err.mean()),mean_predicted_finite_mean_bias=float(pred.mean()),mc_standard_error_of_error_mean=float(err.std(ddof=1)/np.sqrt(1000)),mean_covariance_halfwidth=float(a[:,4].mean()),interpretation='finite-N mean-estimation bias diagnostic'))
(ROOT/'results/measurement_bias_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
with (ROOT/'results/measurement_summary.csv').open('w',newline='') as f:
 fields=['dt','exposure','noise','repeats','positive','positive_Wilson_low','positive_Wilson_high','proxy_coverage','coverage_Wilson_low','coverage_Wilson_high','joint_box_coverage','median_dmu_bound','method_failures'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for x in r:w.writerow(dict(dt=x['dt'],exposure=x['exposure'],noise=x['noise'],repeats=x['repeats'],positive=x['positive']['rate'],positive_Wilson_low=x['positive']['wilson95'][0],positive_Wilson_high=x['positive']['wilson95'][1],proxy_coverage=x['proxy_target_coverage']['rate'],coverage_Wilson_low=x['proxy_target_coverage']['wilson95'][0],coverage_Wilson_high=x['proxy_target_coverage']['wilson95'][1],joint_box_coverage=x['joint_box_coverage']['rate'],median_dmu_bound=x['dmu_quantiles'][1],method_failures=x['method_failures']))
