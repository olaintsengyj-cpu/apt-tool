import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows=json.load(open("/tmp/work/scan2_summary.json")); R0=30
fig,axs=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
for ax,(m,t) in zip(axs,[("conductor",None),("dielectric",8.0)]):
    for depth,ls in ((8.0,"-"),(4.0,"--")):
        rs=[r for r in rows if r["model"]==m and r["depth"]==depth]
        if not rs: continue
        x=[r["F_ratio"] for r in rs]
        ax.plot(x,[r["R_cap"] for r in rs],"s"+ls,color="C1",label=f"R_cap (true curvature over FOV), interface {depth:g} nm")
        ax.plot(x,[r["R_fit_at_xi_sim"] for r in rs],"o"+ls,color="C0",label=f"facet-fit R with the sim's ICF ({rs[0]['xi_sim']:.2f})")
        ax.plot(x,[r["R_fit_at_1p65"] for r in rs],"^"+ls,color="C2",label="facet-fit R with ICF 1.65")
    ax.axhline(R0,color="grey",ls=":",label="initial hemisphere R0 = 30")
    ax.set_xlabel("evaporation field ratio F(MoS$_2$)/F(Al$_2$O$_3$)"); ax.set_title(m); ax.legend(fontsize=7)
axs[0].set_ylabel("radius (nm)")
fig.tight_layout(); fig.savefig("/tmp/work/scan2_radius.png",dpi=140)
