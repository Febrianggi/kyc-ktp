"""Bobot disimpan sebagai int8 per saluran dan dikembalikan ke float32 saat dimuat: seperempat ukuran, hitungannya tetap pecahan."""
import numpy as np, onnx
from onnx import TensorProto, helper, numpy_helper as nh
def ringkas(dari, ke, bit16=()):
    m = onnx.load(dari); g = m.graph; bobot, node = [], []
    for t in g.initializer:
        a = nh.to_array(t)
        if a.dtype != np.float32 or a.size <= 256: bobot.append(t); continue
        if a.ndim < 2 or any(k in t.name for k in bit16):
            bobot.append(nh.from_array(a.astype(np.float16), t.name + "_h")); node.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT)); continue
        s = 1 if a.ndim == 3 else 0
        k = np.moveaxis(a, s, 0).reshape(a.shape[s], -1)
        if a.ndim == 3:                      # bobot LSTM: arah x gerbang x masukan
            k = np.abs(k).max(1)
        else: k = np.abs(k).max(1)
        k = np.maximum(k, 1e-8).astype(np.float32) / 127
        b = [1] * a.ndim; b[s] = -1
        bobot += [nh.from_array(np.clip(np.rint(a / k.reshape(b)), -127, 127).astype(np.int8), t.name + "_q"), nh.from_array(k, t.name + "_s"), nh.from_array(np.zeros(len(k), np.int8), t.name + "_z")]
        node.append(helper.make_node("DequantizeLinear", [t.name + "_q", t.name + "_s", t.name + "_z"], [t.name], axis=s))
    lama = list(g.node); del g.initializer[:]; g.initializer.extend(bobot); del g.node[:]; g.node.extend(node + lama)
    onnx.checker.check_model(m); onnx.save(m, ke)
if __name__ == "__main__":
    import sys, os; ringkas(*sys.argv[1:3]); print(sys.argv[2], os.path.getsize(sys.argv[2]))
