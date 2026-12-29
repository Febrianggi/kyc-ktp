"""Jalankan: python app.py, lalu buka http://localhost:8000"""
import threading

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

import ktp

BATAS = 15 * 1024 * 1024
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])   # hanya dari komputer ini
pembaca, kunci = ktp.Pembaca(), threading.Lock()


def _baca(data, putar):
    try: img, asli = ktp.buka(data)
    except ValueError as e: raise HTTPException(415, str(e))
    with kunci:                        # satu foto sekaligus, supaya memori GPU tidak berebut
        return ktp.untuk_layar(pembaca.baca(img, putar), img, asli)


@app.post("/baca")
async def baca(request: Request, putar: int | None = None):
    if putar not in (None, 0, 90, 180, 270): raise HTTPException(422, "Unknown rotation.")
    data = b""
    async for potong in request.stream():
        data += potong
        if len(data) > BATAS: raise HTTPException(413, "The photo is larger than 15 MB. Make it smaller, then try again.")
    return await run_in_threadpool(_baca, data, putar)


app.mount("/", StaticFiles(directory=ktp.Path(__file__).with_name("web"), html=True))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
