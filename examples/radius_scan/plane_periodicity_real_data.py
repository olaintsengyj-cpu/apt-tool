import numpy as np
d=np.load("planes_in.npz",allow_pickle=True); V,tx,ty,ion=d["V"],d["tx"],d["ty"],d["ion"]
sap=np.isin(ion,["Al","O","O2","AlO","Al2O","AlO2","Al2O2","AlH","AlOH2","AlO2H"])
start=np.searchsorted(V,0.35*V[-1]); bw=10.0; bins=np.arange(V[start],V[-1],bw)
def spec(m):
    h,_=np.histogram(V[m],bins=bins); h=h-np.convolve(h,np.ones(51)/51,mode="same")
    P=np.abs(np.fft.rfft(h*np.hanning(len(h))))**2; f=np.fft.rfftfreq(len(h),bw); return f,P
base=sap.copy(); base[:start]=False
out=[]
for cx in np.arange(-0.27,0.28,0.05):
    for cy in np.arange(-0.27,0.28,0.05):
        if np.hypot(cx,cy)>0.29: continue
        m=base&(np.hypot(tx-cx,ty-cy)<0.03)
        if m.sum()<3000: continue
        f,P=spec(m); band=(f>1/3000)&(f<1/150)
        Pn=P/np.median(P[band])
        k=np.argmax(Pn*band); w=(1/f>370)&(1/f<440)
        out.append((cx,cy,m.sum(),1/f[k],Pn[band].max(),Pn[w].max()))
out=np.array(out)
for r in out[np.argsort(-out[:,4])][:12]: print(np.round(r,2))
print("median max-peak", np.median(out[:,4]))
m=base&(np.hypot(tx-0.12,ty-0.13)<0.03); f,P=spec(m); band=(f>1/3000)&(f<1/150); Pn=P/np.median(P[band]); print("pole r0.03 max", Pn[band].max(), 1/f[np.argmax(Pn*band)])
# whole detector
f,P=spec(base); Pn=P/np.median(P[band]); print("whole detector peak", 1/f[np.argmax(Pn*band)], Pn[band].max())
