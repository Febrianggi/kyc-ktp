"""Uji seluruh langkah baca pada foto kartu buatan yang tidak dipakai melatih."""
import sys,time,numpy as np; sys.path[:0]=[__file__.rsplit("nilai.py",1)[0] or ".",__file__.rsplit("nilai.py",1)[0]+".."]
import kartu as KB, ktp, random
def jalan(n,lebar,P=None,awal=0):
    P=P or ktp.Pembaca(); B={}; tot=0; yk=[]; nr=lambda s:s.replace(" ","").replace(".","")
    for b in range(n):
        r=random.Random(99_000_000_000+awal+b); k,p,t,foto,T=KB.contoh(99_000_000_000+awal+b,lebar)
        im=np.repeat(foto[...,None],3,2); h=P.baca(im)["isi"]; d={}
        for i,k2 in enumerate(ktp.BARIS): d[k2]=t[i][1:]
        d["jenis_kelamin"],g=d["jenis_kelamin"].split("n"); d["gol_darah"]=g or "-"
        if len(t)==14: d["alamat"]+=" "+t[13]
        for k2,v in d.items():
            ok=nr(h[k2]["nilai"])==nr(v); B.setdefault(k2,[]).append(ok); yk.append((h[k2]["yakin"],h[k2]["cek"],ok,k2,v,h[k2]["nilai"]))
    return B,yk
if __name__=="__main__":
    n=int(sys.argv[1])
    for lb in [int(x) if x!="acak" else None for x in sys.argv[2:]]:
        t=time.time(); B,yk=jalan(n,lb); print(lb,"rata",round(np.mean([np.mean(v) for v in B.values()]),3),{k:round(float(np.mean(v)),2) for k,v in B.items()},f"{(time.time()-t)/n:.1f}s/kartu")
        diam=[y for y in yk if not y[2] and not y[1]]; print("   salah tanpa tanda:",len(diam),"dari",len(yk),"| benar tapi ditandai:",sum(y[2] and bool(y[1]) for y in yk)); print("   ",[(y[3],y[4],y[5],round(y[0],2)) for y in diam[:12]])
