import torch, torch.nn as nn, torch.nn.functional as F
HURUF=" ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,-/'():&+"+"abcdefghijklmn"      # huruf kecil = label barisnya
def kb(a,b,k=3,s=1,g=1): return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,groups=g,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class Res(nn.Module):
    def __init__(s,c,t=None):
        super().__init__(); t=t or c; s.a=kb(c,t); s.b=nn.Sequential(nn.Conv2d(t,c,3,1,1,bias=False),nn.BatchNorm2d(c))
    def forward(s,x): return F.relu(x+s.b(s.a(x)))
class Baca(nn.Module):
    """32 x 640 abu-abu -> 160 langkah CTC."""
    def __init__(s,n=len(HURUF)+1,h=128):
        super().__init__()
        s.c=nn.Sequential(kb(1,20,3,2),kb(20,48,3,2),Res(48),Res(48),kb(48,96,3,(2,1)),Res(96,64),kb(96,128,3,(2,1)),Res(128,96),nn.Conv2d(128,160,(2,3),1,(0,1),bias=False),nn.BatchNorm2d(160),nn.ReLU())
        s.r=nn.LSTM(160,h,2,bidirectional=True,dropout=.1); s.d=nn.Dropout(.1); s.o=nn.Linear(2*h,n)
    def forward(s,x):
        y=s.c(x).squeeze(2).permute(2,0,1); y,_=s.r(y); return s.o(s.d(y))          # T,B,C
class Letak(nn.Module):
    """208 x 320 abu-abu -> peta 52 x 80 untuk 14 baris x 3 titik, ada tidaknya baris alamat kedua, dan arah kartu."""
    def __init__(s):
        super().__init__()
        s.a=nn.Sequential(kb(1,16,3,2),Res(16)); s.b=nn.Sequential(kb(16,32,3,2),Res(32)); s.c=nn.Sequential(kb(32,64,3,2),Res(64)); s.d=nn.Sequential(kb(64,96,3,2),Res(96,64),kb(96,96,3,2),Res(96,64),Res(96,64))
        s.e=nn.Conv2d(96,64,1); s.f=kb(64,64); s.g=nn.Conv2d(64,48,1); s.h=nn.Sequential(nn.Conv2d(32,48,1),nn.ReLU()); s.p=nn.Sequential(kb(48,48),nn.Conv2d(48,42,1)); s.k=nn.Linear(96,5)
    def forward(s,x):
        a=s.a(x); b=s.b(a); c=s.c(b); d=s.d(c); k=s.k(d.mean((2,3)))
        y=s.f(s.e(F.interpolate(d,size=(26,40),mode="bilinear",align_corners=False))+c); y=s.g(F.interpolate(y,size=(52,80),mode="bilinear",align_corners=False))+s.h(b)
        return s.p(y),k
