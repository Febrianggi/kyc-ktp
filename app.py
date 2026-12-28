"""Jalankan: python app.py, lalu buka http://localhost:8000"""
import base64
import io
import threading

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware

import contoh
import ktp

Image.MAX_IMAGE_PIXELS = None                 # batasnya diperiksa sendiri di _baca
BATAS = 15 * 1024 * 1024
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])   # hanya dari komputer ini
pembaca, kunci = ktp.Pembaca(), threading.Lock()


def _baca(data, putar):
    try:
        img = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"])
        if img.width * img.height > 60_000_000: raise HTTPException(413, "The image is larger than 60 megapixels. Make it smaller, then try again.")
        img = ImageOps.exif_transpose(img).convert("RGB")                  # ikuti arah kamera ponsel
    except (OSError, ValueError, SyntaxError):
        raise HTTPException(415, "This file is not an image that can be opened. Use JPG, PNG, or WEBP.")
    asli = img.size
    img.thumbnail((2400, 2400))
    skala = asli[0] / img.width
    with kunci:                        # satu foto sekaligus, supaya memori GPU tidak berebut
        h = pembaca.baca(np.asarray(img), putar)
    kartu = cv2.imencode(".jpg", cv2.cvtColor(h["kartu"], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    return dict(
        kartu="data:image/jpeg;base64," + base64.b64encode(kartu).decode(), ukuran_kartu=[ktp.W, ktp.H], ukuran_foto=asli,
        sudut=(h["sudut"] * skala).round(1).tolist(), ketemu=h["ketemu"], jumlah=h["jumlah"], arah=h["arah"],
        miring=round(h["miring"]), lebar=round(h["lebar"] * skala), lebar_min=ktp.LEBAR_MIN, buram=h["tajam"] < ktp.TAJAM_MIN, silau=h["silau"] > .05, terbaca=h["label"],
        isi=[dict(kunci=k, label=ktp.LABEL[k], nilai=v.get("nilai", ""), cek=v.get("cek", ""), cocok=v.get("cocok"), pilihan=ktp.PILIHAN.get(k),
                  kotak=[float(x) for x in v["kotak"]] if v.get("kotak") else None)
             for k in ktp.URUTAN for v in [h["isi"].get(k, {})]])


@app.post("/baca")
async def baca(request: Request, putar: int | None = None):
    if putar not in (None, 0, 90, 180, 270): raise HTTPException(422, "Unknown rotation.")
    data = b""
    async for potong in request.stream():
        data += potong
        if len(data) > BATAS: raise HTTPException(413, "The photo is larger than 15 MB. Make it smaller, then try again.")
    return await run_in_threadpool(_baca, data, putar)


@app.get("/contoh.jpg")
def kartu_contoh():
    img = cv2.cvtColor(contoh.foto(sudut=158, lebar_kartu=980, miring=.02, benih=3), cv2.COLOR_RGB2BGR)
    return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg")


app.mount("/", StaticFiles(directory=ktp.Path(__file__).with_name("web"), html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
