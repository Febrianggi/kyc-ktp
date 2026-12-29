"""Foto KTP buatan: kartu digambar, dirusak seperti foto sungguhan, lalu diluruskan lagi dengan sudut yang sedikit meleset."""
import functools, glob, os, random
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
import isi
cv2.setNumThreads(1)
W,H=1284,810
# Huruf: Liberation dan DejaVu dari sistem, ditambah berkas .ttf di latih/huruf/ (OCR-A, Arimo, Roboto, dan sejenisnya; tidak ikut di repo)
SINI=os.path.dirname(os.path.abspath(__file__))
F=lambda *p:[f for q in p for f in glob.glob(q)]
L="/usr/share/fonts/truetype/"
ARIAL=F(L+"liberation/LiberationSans-Regular.ttf",L+"liberation/LiberationSans-Bold.ttf",SINI+"/huruf/arimo*",L+"freefont/FreeSans.ttf",L+"freefont/FreeSansBold.ttf")
LAIN=[f for f in F(SINI+"/huruf/*") if not any(k in f for k in("OCR","mono","cousine","arimo"))]+F(L+"dejavu/DejaVuSans.ttf",L+"dejavu/DejaVuSans-Bold.ttf",L+"dejavu/DejaVuSansCondensed*",L+"crosextra/Carlito-*",L+"liberation/LiberationSansNarrow-*")
LAIN=[f for f in LAIN if "Italic" not in f and "Oblique" not in f]
OCRA=F(SINI+"/huruf/OCRA*"); MONO=F(SINI+"/huruf/*mono*",SINI+"/huruf/OCRB*",SINI+"/huruf/cousine*")
assert ARIAL and LAIN and OCRA and MONO
@functools.lru_cache(600)
def hf(f,px): return ImageFont.truetype(f,px)
BARIS=["nik","nama","tempat_tgl_lahir","jenis_kelamin","alamat","rt_rw","kel_desa","kecamatan","agama","status_perkawinan","pekerjaan","kewarganegaraan","berlaku_hingga"]
LABEL=["NIK","Nama","Tempat/Tgl Lahir","Jenis Kelamin","Alamat","RT/RW","Kel/Desa","Kecamatan","Agama","Status Perkawinan","Pekerjaan","Kewarganegaraan","Berlaku Hingga"]
TANDA="abcdefghijklm"; GOL="n"        # satu huruf kecil mewakili satu label
def latar(r,n):
    a=np.zeros((H//6,W//6),np.float32)
    g=np.linspace(-1,1,W//6)[None]*r.uniform(-14,14)+np.linspace(-1,1,H//6)[:,None]*r.uniform(-14,14); a+=g
    for _ in range(r.randint(1,4)):
        k=cv2.resize(n.normal(0,r.uniform(3,14),(r.randint(2,9),r.randint(2,12))).astype(np.float32),(W//6,H//6),interpolation=cv2.INTER_CUBIC); a+=k
    a=cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)
    if r.random()<.75:
        m=np.zeros((H,W),np.float32)
        for _ in range(r.randint(1,3)):
            s=r.randint(6,60); d=r.uniform(-1.5,1.5); t=r.randint(1,max(1,s//3))
            if r.random()<.5:
                for x in range(-H,W+H,s): cv2.line(m,(x,0),(int(x+d*H),H),r.uniform(.4,1),t)
            else:
                c=(r.randint(-200,W+200),r.randint(-200,H+200))
                for q in range(s,1700,s): cv2.ellipse(m,c,(q,int(q*r.uniform(.5,1))),r.uniform(0,180),0,360,r.uniform(.4,1),t)
        a+=m*r.uniform(-16,16)
    if r.random()<.5: a+=cv2.resize(n.normal(0,r.uniform(1,8),(H//r.choice([2,3,4]),W//3)).astype(np.float32),(W,H))
    return a
def gambar(r,n):
    d=isi.acak(r); dasar=r.uniform(150,235) if r.random()<.9 else r.uniform(100,150)
    bg=np.clip(dasar+latar(r,n),20,255); m=Image.new("L",(W,H),0); D=ImageDraw.Draw(m)
    fv=r.choice(ARIAL) if r.random()<.7 else r.choice(LAIN); fl=fv if r.random()<.6 else (r.choice(ARIAL) if r.random()<.7 else r.choice(LAIN))
    x=r.random(); fn=r.choice(OCRA) if x<.6 else r.choice(MONO) if x<.8 else fv
    px=r.randint(24,31); pxl=px+r.choice([-3,-2,-1,0,0,0,1]); pn=r.randint(34,46)
    p=r.uniform(.0425,.0475)*H; y0=r.uniform(.175,.262)*H; gap=r.uniform(.055,.078)*H
    xl=r.uniform(.022,.06)*W; xc=r.uniform(.215,.275)*W; xv=xc+r.uniform(8,24); ind=r.choice([0,0,0,r.uniform(.02,.06)*W])
    if xc-xl<.19*W: pxl=min(pxl,26)
    teb=r.choice([0,0,0,0,1]) if px>26 else 0
    def tulis(xy,s,f,q,anchor="ls",sk=0,teb=0):
        if sk:
            X=xy[0]
            for c in s: D.text((X,xy[1]),c,255,hf(f,q),anchor="ls",stroke_width=teb); X+=D.textlength(c,hf(f,q))+sk
            return X
        D.text(xy,s,255,hf(f,q),anchor=anchor,stroke_width=teb); return xy[0]+D.textlength(s,hf(f,q))
    kx=W//2+r.randint(-60,60)
    tulis((kx,y0-p*r.uniform(2.3,2.7)),d["provinsi"],r.choice([fv,fl]),r.randint(30,38),"ms"); tulis((kx,y0-p*r.uniform(1.2,1.5)),d["kota"],r.choice([fv,fl]),r.randint(30,38),"ms")
    ys=[y0]+[y0+gap+p*i for i in range(12)]; tambah=None; sk=r.choice([0]*8+[r.uniform(-1,1.5)])
    batas=.655*W
    al=d["alamat"]; f=hf(fv,px)
    if D.textlength(al,f)+xv>batas or r.random()<.06:
        kt=al.split(" ")
        if len(kt)>1:
            a=kt[0]; b=1
            while b<len(kt)-1 and D.textlength(a+" "+kt[b],f)+xv<batas-r.uniform(0,60): a+=" "+kt[b]; b+=1
            d["alamat"]=a; tambah=" ".join(kt[b:])
    if tambah:
        geser=r.random()<.75; ys=ys[:5]+[y+p for y in ys[5:]]
        if ys[-1]>.93*H: ys=[y0]+[y0+gap+p*.93*(i+(i>3)) for i in range(12)]; p*=.93
    if r.random()<.5: ys[12]+=r.uniform(0,.018)*H
    akhir=[]; teks=[]; dy=.36          # garis tengah baris terhadap garis dasar huruf besar
    tik=lambda: ":" 
    for i,k in enumerate(BARIS):
        by=ys[i]+(pn if i==0 else px)*dy; v=d[k]; q,ff=(pn,fn) if i==0 else (px,fv)
        lx=xl+(ind if i in(5,6,7) else 0)
        if i==0: tulis((lx,by),"NIK",r.choice([fn,fl]),max(24,int(pn*r.choice([1,1,.8]))))
        else: tulis((lx,by),LABEL[i] if r.random()<.97 else LABEL[i].upper(),fl,pxl,teb=0)
        tulis((xc+(r.uniform(-6,6) if i==0 else 0),by),":",ff,q)
        m2=D.textlength(v,hf(ff,q)); q2=q
        lim=.665*W if k!="jenis_kelamin" else .45*W
        while xv+D.textlength(v,hf(ff,q2))+max(0,sk)*len(v)>lim and q2>14: q2-=1
        ujung=tulis((xv,by),v,ff,q2,sk=sk if i else 0,teb=teb)
        t=TANDA[i]+v; akhir.append(ujung-lx)
        if i==3:
            gx=r.uniform(.44,.48)*W; gx=max(gx,ujung+12); ge=tulis((gx,by),r.choice(["Gol. Darah","Gol. Darah","Gol Darah","Gol.Darah"]),fl,pxl)
            cx=max(ge+4,r.uniform(.575,.61)*W); cx=min(cx,.63*W); c2=tulis((cx,by),":",ff,q); t+=GOL+d["gol_darah"]; tulis((c2+r.uniform(3,14),by),d["gol_darah"],ff,q2,teb=teb)
        teks.append(t); akhir[-1]=(.68*W if i==3 else akhir[-1])
    if tambah:
        by=ys[4]+p+px*dy; akhir.append(tulis((xv,by),tambah,fv,px,sk=sk,teb=teb)-xl)
    # pasfoto, kota dan tanggal terbit, tanda tangan
    fx0,fy0=int(r.uniform(.67,.71)*W),int(y0+r.uniform(-.06,.03)*H); fw,fh=int(r.uniform(.21,.27)*W),int(r.uniform(.42,.52)*H)
    xk=fx0+fw//2+r.randint(-15,15); yk=fy0+fh+r.uniform(.03,.06)*H
    tulis((xk,yk+px*.4),d["ttd"][0],fv,min(px,int(px*.33*W/max(1,D.textlength(d["ttd"][0],hf(fv,px))))),"ms"); tulis((xk,yk+px*.4+p),d["ttd"][1],fv,px,"ms")
    if r.random()<.8:
        P=[(xk+r.randint(-100,100),yk+p*2.6+r.randint(-45,45)) for _ in range(r.randint(3,9))]; D.line(P,fill=230,width=r.randint(1,5),joint="curve")
    a=np.asarray(m,np.float32)/255*r.uniform(.75,1); tinta=r.uniform(5,70); g=bg*(1-a)+tinta*a
    ph=np.clip(r.uniform(60,190)+cv2.resize(n.normal(0,r.uniform(20,70),(r.randint(3,12),r.randint(3,9))).astype(np.float32),(fw,fh),interpolation=cv2.INTER_CUBIC),0,255)
    y1=max(0,fy0); y2=min(H,fy0+fh); x2=min(W,fx0+fw); g[y1:y2,fx0:x2]=ph[y1-fy0:y2-fy0,:x2-fx0]
    ang=np.array(ys,np.float32)
    titik=np.float32([[[xl+(ind if i in(5,6,7) else 0),y],[xc,y],[.6*W,y]] for i,y in enumerate(ang)])
    if tambah: titik=np.concatenate([titik,np.float32([[[xl,ys[4]+p],[xc,ys[4]+p],[.6*W,ys[4]+p]]])]); teks.append(tambah)
    return np.clip(g,0,255).astype(np.uint8),titik,teks,akhir
def proy(M,p): q=cv2.perspectiveTransform(p.reshape(-1,1,2).astype(np.float32),M); return q.reshape(p.shape)
def rusak(r,n,g,titik,sulit=None):
    """Kembalikan foto (abu-abu) dan titik di foto, beserta sudut kartu."""
    x=r.random(); w=int(np.exp(r.uniform(np.log(185),np.log(420)))) if x<.5 else int(np.exp(r.uniform(np.log(420),np.log(1150))))
    if sulit: w=sulit
    bersih=w<400 and r.random()<.6          # gambar kecil dari web: sumbernya jernih, lalu dikecilkan
    w0=w
    if bersih: w=r.randint(500,1100)
    elif r.random()<.35: w=int(min(1200,w*r.uniform(1.1,2.6)))        # difoto lebih besar, lalu dikecilkan
    s=w/W; t=(W*s,H*s); k=g
    kabur=0 if bersih else r.choice([0,0,0,r.uniform(.2,1.1 if w0>450 else .6)])
    kecil=cv2.resize(k,(max(8,round(t[0])),max(8,round(t[1]))),interpolation=r.choice([cv2.INTER_AREA,cv2.INTER_AREA,cv2.INTER_AREA,cv2.INTER_LANCZOS4 if s>.6 else cv2.INTER_AREA]))
    m=int(w*r.uniform(.02,.12)); hh,ww=kecil.shape
    ruang=np.full((hh+2*m,ww+2*m),r.uniform(20,245),np.float32)+cv2.resize(n.normal(0,r.uniform(2,30),(4,5)).astype(np.float32),(ww+2*m,hh+2*m))
    c=np.float32([[0,0],[ww,0],[ww,hh],[0,hh]]); a=np.deg2rad(r.uniform(-1,1)*r.choice([0,3,12])); pr=r.choice([0,.01,.03,.05])
    q=c-[ww/2,hh/2]; q=q@np.float32([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]); q=q*r.uniform(.9,1)+[ww/2+m,hh/2+m]+n.uniform(-pr,pr,(4,2))*ww; q=q.astype(np.float32)
    M=cv2.getPerspectiveTransform(c,q)
    foto=cv2.warpPerspective(kecil,M,ruang.shape[::-1],flags=r.choice([cv2.INTER_LINEAR,cv2.INTER_CUBIC])).astype(np.float32); mm=cv2.warpPerspective(np.full(kecil.shape,255,np.uint8),M,ruang.shape[::-1]).astype(np.float32)/255
    foto=foto+ruang*(1-mm)
    if w0<380 and w>w0*1.05: kabur*=w/w0
    S=np.diag([kecil.shape[1]/W,kecil.shape[0]/H,1]).astype(np.float64); T=M@S
    if kabur: foto=cv2.GaussianBlur(foto,(0,0),kabur)
    if not bersih and r.random()<.08:
        l=r.choice([3,5]); kk=np.zeros((l,l),np.float32); cv2.line(kk,(0,r.randint(0,l-1)),(l-1,r.randint(0,l-1)),1); foto=cv2.filter2D(foto,-1,kk/kk.sum())
    f=foto.shape
    if r.random()<.45: foto=foto*cv2.resize(n.uniform(r.uniform(.45,.9),1.12,(2,3)).astype(np.float32),f[::-1])
    if r.random()<.08: 
        cx,cy=r.uniform(0,f[1]),r.uniform(0,f[0]); yy,xx=np.mgrid[:f[0],:f[1]]; foto=foto+r.uniform(30,130)*np.exp(-(((xx-cx)/(f[1]*r.uniform(.05,.25)))**2+((yy-cy)/(f[0]*r.uniform(.05,.25)))**2))
    if r.random()<.5: foto=(foto-128)*r.uniform(.7 if w0<450 else .5,1.35)+128+r.uniform(-25,25)
    if r.random()<(.25 if bersih else .6): foto=foto+n.normal(0,r.uniform(.5,9 if w0>450 else 3),f)
    u=lambda z:np.clip(z,0,255).astype(np.uint8)
    foto=u(foto)
    if r.random()<.35: foto=cv2.imdecode(cv2.imencode(".jpg",foto,[1,r.randint(40,95)])[1],0)
    if w!=w0:
        z=w0/w; b=(max(8,round(f[1]*z)),max(8,round(f[0]*z))); foto=cv2.resize(foto,b,interpolation=cv2.INTER_AREA) if r.random()<.5 else np.asarray(Image.fromarray(foto).resize(b,r.choice([Image.LANCZOS,Image.BICUBIC,Image.BILINEAR,Image.HAMMING]))); T=np.diag([b[0]/f[1],b[1]/f[0],1])@T
    if r.random()<.3: foto=u(cv2.addWeighted(foto.astype(np.float32),1+(z:=r.uniform(.3,1.6)),cv2.GaussianBlur(foto,(0,0),r.uniform(.6,1.5)).astype(np.float32),-z,0))
    if r.random()<.8: foto=cv2.imdecode(cv2.imencode(".jpg",foto,[1,r.choice([r.randint(18,50),r.randint(50,95),r.randint(60,95)])])[1],0)
    if r.random()<.06:
        z=r.uniform(1.2,2.5); f=foto.shape; foto=cv2.resize(foto,None,fx=z,fy=z,interpolation=r.choice([cv2.INTER_LINEAR,cv2.INTER_CUBIC])); T=np.diag([foto.shape[1]/f[1],foto.shape[0]/f[0],1])@T
    return foto,T
def lurus(r,n,foto,T):
    """Luruskan dengan sudut kartu yang meleset, seperti hasil segmentasi."""
    sudut=proy(T,np.float32([[0,0],[W,0],[W,H],[0,H]])); e=r.choice([.006,.012,.02,.04])
    b=np.linalg.norm(sudut[1]-sudut[0]); q=sudut+n.normal(0,1,(4,2))*e*b*.6+(sudut-sudut.mean(0))*r.uniform(-.02,.035)
    if r.random()<.05: h,w=foto.shape; q=np.float32([[0,0],[w,0],[w,h],[0,h]])
    P=cv2.getPerspectiveTransform(q.astype(np.float32),np.float32([[0,0],[W,0],[W,H],[0,H]]))
    s=b/W
    if s>1.05: foto=cv2.GaussianBlur(foto,(0,0),.45*s)
    return cv2.warpPerspective(foto,P,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),P@T
@functools.lru_cache(6)
def gambar_(b): return gambar(random.Random(b),np.random.default_rng(b))
def contoh(benih,sulit=None,lengkap=False,benih2=None):
    r=random.Random(benih2 or benih+1); n=np.random.default_rng(benih2 or benih+1); g,titik,teks,p=gambar_(benih); foto,T=rusak(r,n,g,titik,sulit); k,M=lurus(r,n,foto,T)
    return (k,proy(M,titik),teks,p) if lengkap else (k,proy(M,titik),teks,foto,T)
TS,LS=32,640
def potong(k,a,c,e,geser=(0,0,0)):
    """Potongan satu baris 32 x 640. a awal label, c titik dua, e titik di 0,6 lebar kartu."""
    a,c,e=(np.asarray(v,np.float64) for v in(a,c,e)); d=(e-a)/np.linalg.norm(e-a); u=np.array([-d[1],d[0]])
    x0=a[0]-.012*W; pj=.655*W*1.0; o=a+d*((x0-a[0])/d[0]); sk=pj/LS; t=.0525*H/TS
    M=np.float64([[d[0]*sk,u[0]*t*(1+geser[1]),o[0]+u[0]*(geser[0]-16*t*(1+geser[1]))+geser[2]],[d[1]*sk,u[1]*t*(1+geser[1]),o[1]+u[1]*(geser[0]-16*t*(1+geser[1]))]])
    return cv2.warpAffine(k,M,(LS,TS),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
