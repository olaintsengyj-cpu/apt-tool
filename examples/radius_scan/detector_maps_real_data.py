import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
d=np.load("poles_df.npz", allow_pickle=True)
tx,ty,ion=np.tan(d["tx"]),np.tan(d["ty"]),d["ion"]
sap=np.isin(ion,["Al","O","O2","AlO","Al2O","AlO2","Al2O2","AlH","AlOH2","AlO2H"])
idx=np.nonzero(sap)[0]; late=idx[len(idx)//2:]
mol=np.isin(ion,["AlO","Al2O","AlO2","Al2O2","AlOH2","AlO2H","O2"])
L=0.4; nb=240
def H(sel): return np.histogram2d(tx[sel],ty[sel],bins=nb,range=[[-L,L],[-L,L]])[0]
Hd=H(late); Hm=H(late[mol[late]]); HO=H(late[np.isin(ion[late],["O","O2"])]); HAl=H(late[ion[late]=="Al"])
inside=(np.add.outer(np.linspace(-L,L,nb)**2,np.linspace(-L,L,nb)**2)<0.33**2)
# row profile (stripes)
row=Hd.sum(0)/np.maximum(inside.sum(0),1)
prof=row[inside.sum(0)>50]
f=np.abs(np.fft.rfft(prof-prof.mean())); k=np.argmax(f[3:])+3
print("stripe period in tan:", 2*L/nb*len(prof)/k)
destripe=Hd/ (Hd.sum(0,keepdims=True)/np.maximum(inside.sum(0,keepdims=True),1)+1e-9)
maps={"density / smooth":Hd/(gaussian_filter(Hd,10)+1e-9),"density, de-striped":destripe/(gaussian_filter(destripe,10)+1e-9),
      "molecular-ion fraction":gaussian_filter(Hm,2)/(gaussian_filter(Hd,2)+1e-9),"O / (O+Al) counts":gaussian_filter(HO,2)/(gaussian_filter(HO+HAl,2)+1e-9)}
fig,axs=plt.subplots(1,4,figsize=(20,5.2))
for ax,(k_,m) in zip(axs,maps.items()):
    m=np.where(inside,m,np.nan); v=np.nanpercentile(m,[3,97])
    ax.imshow(gaussian_filter(np.nan_to_num(m,nan=np.nanmean(m)),1).T,origin="lower",extent=[-L,L,-L,L],cmap="gray",vmin=v[0],vmax=v[1])
    ax.set_title(k_); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig("poles_map2.png",dpi=100)
