import json, glob, numpy as np, os
rows=[]
src={"conductor_8_F20":"/tmp/work/rad_c8","conductor_8_F30":"/tmp/work/rad_equal_c8","dielectric_8_F20":"/tmp/work/rad_d8"}
for d in sorted(glob.glob("/tmp/work/scan2/*/radius_report.json")): src[d.split("/")[-2]]=os.path.dirname(d)
for k,d in src.items():
    p=d+"/radius_report.json"
    if not os.path.exists(p): continue
    r=json.load(open(p)); g=r["geometry_median_before_interface"]; f=r["facet_fit"][f"{r['xi_sim']:.3f}"]
    m,t,F=k.split("_"); F=float(F[1:])
    C=g["C_fit"]
    rows.append(dict(case=k,model=m,depth=float(t),F_ratio=round(F/30,2),xi_sim=round(r["xi_sim"],2),R_cap=round(g["R_cap"],1),
        R_apex=round(min(g["R_apex"],999),1),r_fov=round(g["r_fov"],1),R_fit_at_xi_sim=round(f["R"],1),
        R_fit_at_1p65=round((C/1.65**4)**(1/3),1),C=round(C)))
rows.sort(key=lambda x:(x["model"],x["depth"],x["F_ratio"]))
for x in rows: print(x)
json.dump(rows,open("/tmp/work/scan2_summary.json","w"),indent=1)
