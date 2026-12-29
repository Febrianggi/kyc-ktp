"""python ekspor.py hasil/m.pt ../web/model. Model kartu: ekspor best_ktp_seg.pt ke ONNX, lalu ringkas.py."""
import sys,os,torch; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from model import *; from ringkas import ringkas
class R2(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x): return s.m(x).permute(1,0,2)
def ekspor(ckpt,ke):
    z=torch.load(ckpt); r,l=Baca(),Letak(); r.load_state_dict(z["R"]); l.load_state_dict(z["L"]); r.eval(); l.eval()
    torch.onnx.export(R2(r),torch.zeros(14,1,32,640),"r.onnx",input_names=["x"],output_names=["y"],dynamic_axes={"x":{0:"b"},"y":{0:"b"}},opset_version=17,dynamo=False)
    torch.onnx.export(l,torch.zeros(1,1,208,320),"l.onnx",input_names=["x"],output_names=["y","k"],opset_version=17,dynamo=False)
    ringkas("r.onnx",ke+"/baris.onnx"); ringkas("l.onnx",ke+"/letak.onnx"); os.remove("r.onnx"); os.remove("l.onnx"); return z["u"]
if __name__=="__main__": print(ekspor(*sys.argv[1:3])); print([(f,os.path.getsize(sys.argv[2]+"/"+f)) for f in os.listdir(sys.argv[2])])
