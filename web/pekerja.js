/* Pembaca di browser: ktp.py dijalankan Pyodide, modelnya dijalankan ONNX Runtime. Foto tidak keluar dari halaman ini. */
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/', ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
const kabar = t => postMessage({ kabar: t });
let siap;

async function ambil(alamat) {
  const r = await fetch(alamat);
  if (!r.ok) throw new Error(alamat + ' ' + r.status);
  return r.arrayBuffer();
}

async function siapkan() {
  kabar('Downloading the reader, about 27 MB the first time');
  importScripts(PYODIDE + 'pyodide.js', ORT + 'ort.wasm.min.js');
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;           // lebih dari satu butuh header yang tidak dikirim GitHub Pages
  const sesi = {};
  const [py, kode, wilayah] = await Promise.all([
    loadPyodide({ indexURL: PYODIDE }).then(async py => { await py.loadPackage(['numpy', 'pillow']); return py; }),
    ambil('../ktp.py'), ambil('../wilayah.csv.gz'),
    ...['kartu', 'letak', 'baris'].map(async m => { sesi[m] = await ort.InferenceSession.create(await ambil(`model/${m}.onnx`)); })
  ]);
  py.FS.writeFile('ktp.py', new Uint8Array(kode));
  py.FS.writeFile('wilayah.csv.gz', new Uint8Array(wilayah));
  py.globals.set('jalan', async (m, data, ukuran) => {
    const s = sesi[m], y = await s.run({ x: new ort.Tensor('float32', data, ukuran) });
    return s.outputNames.map(n => [y[n].data, y[n].dims]);
  });
  await py.runPythonAsync(`
import json
import numpy as np
from pyodide.ffi import to_js
import ktp

async def baca(data, piksel, w, h, putar):
    try: img, asli = ktp.buka(data.to_py(), np.asarray(piksel.to_py(), np.uint8).reshape(h, w, 4)[..., :3].copy() if piksel else None)
    except ValueError as e: return json.dumps(dict(galat=str(e)))
    langkah, balas = ktp.baca(img, putar), None
    while True:
        try: model, x = langkah.send(balas)
        except StopIteration as e: return json.dumps(dict(hasil=ktp.untuk_layar(e.value, img, asli)))
        y = [np.asarray(d.to_py()).reshape(u.to_py()) for d, u in await jalan(model, to_js(np.ascontiguousarray(x, np.float32).ravel()), to_js(list(x.shape)))]
        balas = y if len(y) > 1 else y[0]
`);
  return py.globals.get('baca');
}

async function piksel(data) {             // null kalau browser tidak sanggup, lalu fotonya dibuka Pillow
  try {
    const p = await createImageBitmap(new Blob([data]), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const { width: w, height: h } = p;
    if (w * h > 60e6) return [null, 0, 0];
    const c = new OffscreenCanvas(w, h).getContext('2d');
    c.drawImage(p, 0, 0);
    p.close();
    return [c.getImageData(0, 0, w, h).data, w, h];
  } catch { return [null, 0, 0]; }
}

onmessage = async ({ data: { data, putar } }) => {
  let baca;
  try { baca = await (siap ??= siapkan()); }
  catch (e) { console.error(e); return postMessage({ rusak: 'The reader could not be downloaded. Check your internet connection, then try again.' }); }
  try {
    kabar('Finding the card and reading its text');
    postMessage(JSON.parse(await baca(new Uint8Array(data), ...await piksel(data), putar)));
  } catch (e) { console.error(e); postMessage({ rusak: 'The photo could not be read. Try again, or use another photo.' }); }
};
