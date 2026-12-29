"""Latih model letak dan baris dari kartu buatan: python latih.py <menit> <laju>. Melanjutkan hasil/m.pt kalau ada."""
import sys,time,random,os,numpy as np,torch,torch.nn.functional as F,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from kartu import *; from model import *
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"hasil"); os.makedirs(D,exist_ok=True); KE={c:i+1 for i,c in enumerate(HURUF)}
def kode(t): return [KE[c] for c in t if c in KE]
def norm(x): x=x.astype(np.float32); return (x-x.mean())/(x.std()+8)
def satu(b,sulit=None,uji=False):
    k,p,t,ak=contoh(b//2,sulit,True,b); r=random.Random(b+7); s=[];y=[];w=[]
    for i,q in enumerate(p):
        g=(0,0,0) if uji else (r.gauss(0,2),r.gauss(0,.05),r.gauss(0,4)); s.append(norm(potong(k,*q,geser=g))); y.append(t[i]); w.append(ak[i]/(.655*W)*640+12+30 if r.random()<.8 else 640)
    if not uji:
        z=p[12]+(p[12]-p[11])*r.uniform(1.6,2.2); s.append(norm(potong(k,*z))); y.append(""); w.append(300)
    l=cv2.resize(k,(320,208),interpolation=cv2.INTER_AREA); return np.stack(s)[:,None],y,l,p,w
class DS(torch.utils.data.IterableDataset):
    def __init__(s,b): s.b=b
    def __iter__(s):
        w=torch.utils.data.get_worker_info(); i=s.b+w.id*50_000_000
        while 1:
            i+=1
            try: yield satu(i)
            except Exception as e:
                if i%1000==0: print("lewati",e,flush=True)
def gab(b):
    s=np.concatenate([x[0] for x in b]); y=[kode(t) for x in b for t in x[1]]; w=np.array([v for x in b for v in x[4]]); pd=np.flatnonzero(w<=400); pj=np.flatnonzero(w>400); u=[(torch.from_numpy(s[q][...,:z]).contiguous(memory_format=torch.channels_last),torch.tensor([c for j in q for c in y[j]]),torch.tensor([len(y[j]) for j in q])) for q,z in((pd,400),(pj,640))]; l=np.stack([x[2] for x in b]); P=np.zeros((len(b),14,3,2),np.float32); a=torch.zeros(len(b))
    for i,x in enumerate(b): P[i,:len(x[3])]=x[3]; a[i]=len(x[3])==14
    ro=[]; kr=[]
    for x in l: k=random.randint(1,3); ro.append(norm(cv2.resize(np.rot90(x,k),(320,208),interpolation=cv2.INTER_AREA))); kr.append(k)
    ro,kr=ro[:4],kr[:4]
    return u,torch.from_numpy(np.stack([norm(x) for x in l]))[:,None],torch.from_numpy(P/[W/80,H/52]).float(),a,torch.from_numpy(np.stack(ro))[:,None],torch.tensor(kr)
def dekode(l):
    i=l.argmax(-1).T.tolist(); return ["".join(HURUF[c-1] for n,c in enumerate(b) if c and (n==0 or c!=b[n-1])) for b in i]
def titik(h):
    """peta -> titik halus (satuan piksel kanvas): rata-rata berbobot di sekitar puncak"""
    B,C,hh,ww=h.shape; q=h.flatten(2).softmax(-1).view(B,C,hh,ww); m=q.flatten(2).argmax(-1); y0,x0=m//ww,m%ww
    gy=torch.arange(hh).view(1,1,-1,1); gx=torch.arange(ww).view(1,1,1,-1); k=((gy-y0[...,None,None]).abs()<=2)&((gx-x0[...,None,None]).abs()<=2); q=q*k; z=q.sum((2,3)); return torch.stack([((q*gx).sum((2,3))/z+.5)*W/80,((q*gy).sum((2,3))/z+.5)*H/52],-1).view(B,14,3,2),m
def uji(R,L,n=60):
    R.eval();L.eval(); o={}
    with torch.no_grad(), torch.autocast("cpu",dtype=torch.bfloat16):
        for nm,sl in(("205",205),("300",300),("acak",None)):
            ok=tot=ok2=0; e=[]; per=np.zeros(13); pn=0
            for b in range(n):
                k,p,t,_,_=contoh(9_000_000_000+b,sl); h,kl=L(torch.from_numpy(norm(cv2.resize(k,(320,208),interpolation=cv2.INTER_AREA)))[None,None]); pp=titik(h.float())[0][0].numpy()
                e.append(np.abs(pp[:len(p)]-p)[...,1].mean())
                for q,c in((p,0),(pp[:len(p)],1)):
                    d=dekode(R(torch.from_numpy(np.stack([norm(potong(k,*z)) for z in q])[:,None])).float())
                    if c==0: ok+=sum(a==b2 for a,b2 in zip(d,t)); tot+=len(t)
                    else: ok2+=sum(a==b2 for a,b2 in zip(d,t)); per+=[a==b2 for a,b2 in zip(d[:13],t)]
                    if b==0 and c==0: cth=list(zip(d,t))[1:5]
            o[nm]=(round(ok/tot,3),round(ok2/tot,3),round(float(np.mean(e)),2)); 
            if nm=="205": print("   per baris",(per/n).round(2).tolist(),cth,flush=True)
    R.train();L.train(); return o
if __name__=="__main__":
    menit=float(sys.argv[1]); lr0=float(sys.argv[2]); torch.set_num_threads(2); torch.manual_seed(0)
    R,L=Baca().to(memory_format=torch.channels_last),Letak().to(memory_format=torch.channels_last); print("param",sum(p.numel() for p in R.parameters()),sum(p.numel() for p in L.parameters()))
    awal=int(time.time())%1_000_000*1000
    if os.path.exists(D+"/m.pt"): z=torch.load(D+"/m.pt"); R.load_state_dict(z["R"]);L.load_state_dict(z["L"]); print("lanjut",z.get("u"))
    op=torch.optim.AdamW([*R.parameters(),*L.parameters()],lr0,weight_decay=.01); dl=iter(torch.utils.data.DataLoader(DS(awal),batch_size=8,num_workers=2,collate_fn=gab,prefetch_factor=6))
    from torch.optim.swa_utils import AveragedModel,get_ema_multi_avg_fn
    ER,EL=(AveragedModel(m,multi_avg_fn=get_ema_multi_avg_fn(.998),use_buffers=True) for m in(R,L))
    t0=time.time(); n=0; ma=None; tu=t0; gx=torch.arange(80)+.5; gy=torch.arange(52)+.5
    while (f:=(time.time()-t0)/60/menit)<1:
        lr=lr0*min(1,(n+1)/200)*(.5+.5*np.cos(np.pi*f)*.98); [g.update(lr=lr) for g in op.param_groups]
        u,l,P,a,ro,kr=next(dl); kl=n%5==0 or n<0
        c=0; nb=sum(len(q[2]) for q in u); m1=m2=torch.zeros(())
        for x,y,ly in u:
            with torch.autocast("cpu",dtype=torch.bfloat16): o=R(x)
            c=c+F.ctc_loss(o.float().log_softmax(-1),y,torch.full((o.shape[1],),o.shape[0]),ly,zero_infinity=True)*len(ly)/nb
        B=len(l)
        if kl:
          with torch.autocast("cpu",dtype=torch.bfloat16): h,k=L(torch.cat([l,ro]).contiguous(memory_format=torch.channels_last))
          T=torch.exp(-((gx-P[...,0:1])**2)/1.3)[...,None,:]*torch.exp(-((gy-P[...,1:2])**2)/.8)[...,:,None]; T=T.flatten(3); T=T/(T.sum(-1,keepdim=True)+1e-6)
          ms=torch.ones(B,14); ms[:,13]=a; m1=-(T*h[:B].float().flatten(2).view(B,14,3,-1).log_softmax(-1)).sum(-1).mean(-1); m1=(m1*ms).sum()/ms.sum()
          k=k.float(); m2=F.cross_entropy(k[:,:4],torch.cat([torch.zeros(B,dtype=torch.long),kr]))+F.binary_cross_entropy_with_logits(k[:B,4],a)
        ls=c+m1*.3+m2*.3; op.zero_grad(set_to_none=True); ls.backward(); torch.nn.utils.clip_grad_norm_([*R.parameters(),*L.parameters()],3.); op.step(); ER.update_parameters(R); kl and EL.update_parameters(L); n+=1
        v=np.array([c.item(),m1.item() if kl else (ma[1] if ma is not None else 0),m2.item() if kl else (ma[2] if ma is not None else 0)]); ma=v if ma is None else ma*.98+v*.02
        if n%200==0: print(n,round((time.time()-t0)/60,1),"mnt",ma.round(3).tolist(),f"{n*112/(time.time()-t0):.0f} baris/s",flush=True)
        if time.time()-tu>900 or n==1500:
            tu=time.time(); torch.save(dict(R=ER.module.state_dict(),L=EL.module.state_dict(),u=n),D+"/m.pt"); print("UJI",uji(ER.module,EL.module,40),flush=True)
    torch.save(dict(R=ER.module.state_dict(),L=EL.module.state_dict(),u=n),D+"/m.pt"); print("AKHIR",uji(ER.module,EL.module,150),flush=True)
