from development import *
for kw in [dict(),dict(damp=.1),dict(damp=.03),dict(damp=.2),dict(damp=.1,lag=.52),dict(damp=.1,lag=.6),dict(damp=.1,lag=.5,gain=42)]:
    print(kw,flush=True)
    rows=[]
    for n,params in enumerate(designs(12,7002)):
        m,x,s,c=trial(params,**kw)
        if (2,5) in m and (3,6) in m and (2,6) in x and (5,3) in x:
            ds=np.stack((m[2,5],m[3,6],x[2,6],x[5,3]))
            if np.all(ds[:,1:]==ds[0,1:]):
                rows.append([n,*ds[0],ds[2,0]-ds[0,0],100*(ds[2,0]/ds[0,0]-1),int(ds[0,0]//100==ds[2,0]//100),int(ds[0,0]//128==ds[2,0]//128)])
    print(np.array(rows).round(2), flush=True)
