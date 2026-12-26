"""Baca KTP dari foto: cari kartu, luruskan, tentukan arah yang benar, lalu OCR."""
import difflib
import gzip
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import cv2
import easyocr
import numpy as np
import torch
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

W, H = 1284, 810                       # kanvas kartu, 1,5 x ukuran di notebook awal
LEBAR_MIN = 450                        # lebar kartu di foto asli (piksel) supaya huruf masih terbaca
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# kunci, label di kartu, posisi baris (pecahan tinggi kartu, dari notebook awal)
BARIS = [("nik", "NIK", .188), ("nama", "Nama", .262), ("tempat_tgl_lahir", "Tempat/Tgl Lahir", .317),
         ("jenis_kelamin", "Jenis Kelamin", .363), ("alamat", "Alamat", .407), ("rt_rw", "RT/RW", .451),
         ("kel_desa", "Kel/Desa", .495), ("kecamatan", "Kecamatan", .542), ("agama", "Agama", .588),
         ("status_perkawinan", "Status Perkawinan", .634), ("pekerjaan", "Pekerjaan", .681),
         ("kewarganegaraan", "Kewarganegaraan", .727), ("berlaku_hingga", "Berlaku Hingga", .787)]
LABEL = {"provinsi": "Provinsi", "kab_kota": "Kabupaten/Kota", "gol_darah": "Gol. Darah", **{k: l for k, l, _ in BARIS}}
URUTAN = ["nik", "nama", "tempat_tgl_lahir", "jenis_kelamin", "gol_darah", "alamat", "rt_rw", "kel_desa", "kecamatan",
          "kab_kota", "provinsi", "agama", "status_perkawinan", "pekerjaan", "kewarganegaraan", "berlaku_hingga"]
BAKU = {"agama": ["ISLAM", "KRISTEN", "KATHOLIK", "KATOLIK", "HINDU", "BUDDHA", "BUDHA", "KONGHUCU",
                  "KEPERCAYAAN TERHADAP TUHAN YME"],
        "jenis_kelamin": ["LAKI-LAKI", "PEREMPUAN"],
        "status_perkawinan": ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"],
        "kewarganegaraan": ["WNI", "WNA"], "berlaku_hingga": ["SEUMUR HIDUP"], "gol_darah": ["-", "A", "B", "AB", "O", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]}
PILIHAN = {k: v for k, v in BAKU.items() if k != "berlaku_hingga"}      # isian yang hanya boleh dari daftar
PEKERJAAN = ["BELUM/TIDAK BEKERJA", "MENGURUS RUMAH TANGGA", "PELAJAR/MAHASISWA", "PEGAWAI NEGERI SIPIL", "KARYAWAN SWASTA",
             "KARYAWAN HONORER", "KARYAWAN BUMN", "KARYAWAN BUMD", "BURUH HARIAN LEPAS", "BURUH TANI/PERKEBUNAN",
             "BURUH NELAYAN/PERIKANAN", "NELAYAN/PERIKANAN", "PETANI/PEKEBUN", "TENTARA NASIONAL INDONESIA", "KEPOLISIAN RI", "WIRASWASTA", "PEDAGANG", "PENSIUNAN"]
BATAS_KANAN = {"jenis_kelamin": .5, "nama": .72, "tempat_tgl_lahir": .72, "alamat": .72}       # batas kanan isian, pecahan lebar kartu
MIRIP_GOL = str.maketrans("80QD4", "BOOOA")                                # B sering terbaca 8, O terbaca 0
MIRIP_ANGKA = str.maketrans("OQDILZSGB", "000112568")


class Pembaca:
    def __init__(self, bobot="best_ktp_seg.pt"):
        self.seg = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1, aux_loss=True)
        self.seg.load_state_dict(torch.load(Path(__file__).parent / bobot, map_location="cpu", weights_only=True))
        self.seg = self.seg.eval().to(DEVICE)
        self.ocr = easyocr.Reader(["id", "en"], gpu=DEVICE == "cuda", verbose=False)

    # 1. Cari kartu ---------------------------------------------------------
    @torch.no_grad()
    def peta(self, img):
        x = cv2.resize(img, (384, 384)).astype(np.float32) / 255
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(DEVICE)
        p = self.seg(x)["out"][0, 0].sigmoid().cpu().numpy()
        return cv2.resize(p, img.shape[1::-1])

    def cari(self, img):
        """Empat sudut kartu terbesar dan jumlah kartu. Sudut None kalau tidak ada kartu."""
        kontur = _kontur(self.peta(img))
        if not kontur: return None, 0
        jumlah = sum(cv2.contourArea(k) > .3 * cv2.contourArea(kontur[0]) for k in kontur)
        x, y, w, h = cv2.boundingRect(kontur[0])
        t, l = img.shape[:2]
        if w * h < .5 * t * l:         # kartu kecil di foto: potong dulu, lalu cari lagi supaya tepinya lebih pas
            m = int(.25 * max(w, h)); x0, y0 = max(0, x - m), max(0, y - m)
            ulang = _kontur(self.peta(img[y0:y + h + m, x0:x + w + m]))
            if ulang and cv2.contourArea(ulang[0]) > .5 * cv2.contourArea(kontur[0]):
                return _segi_empat(ulang[0]) + np.float32([x0, y0]), jumlah
        return _segi_empat(kontur[0]), jumlah

    # 2. OCR ----------------------------------------------------------------
    def teks(self, kartu):
        l, a, b = cv2.split(cv2.cvtColor(kartu, cv2.COLOR_RGB2LAB))
        l = cv2.createCLAHE(1.8, (8, 8)).apply(l)
        kartu = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
        return [dict(x0=min(p[0] for p in k), y0=min(p[1] for p in k), x1=max(p[0] for p in k), y1=max(p[1] for p in k),
                     teks=t.strip(), yakin=float(c)) for k, t, c in self.ocr.readtext(kartu) if t.strip()]

    def nik(self, kartu, kotak):
        """Baca ulang baris NIK dengan angka saja."""
        x0, y0, x1, y1 = kotak
        x0 = max(int(.2 * W), int(x0) - 12)
        potong = kartu[max(0, int(y0) - 8):int(y1) + 8, x0:min(int(.74 * W), int(x1) + 40)]
        if not potong.size: return "", 0.0
        r = sorted(self.ocr.readtext(potong, allowlist="0123456789"), key=lambda r: r[0][0][0])
        return "".join(t for _, t, _ in r), min((float(c) for *_, c in r), default=0.0)

    def sebaris(self, kartu, kotak, huruf=None):
        """Baca satu baris yang letaknya sudah diketahui, bisa dibatasi ke huruf tertentu."""
        x0, y0, x1, y1 = (int(v) for v in kotak)
        potong = cv2.cvtColor(kartu, cv2.COLOR_RGB2GRAY)[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        if min(potong.shape) < 8: return "", 0.0
        potong = cv2.resize(potong, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
        r = self.ocr.recognize(potong, [[0, potong.shape[1], 0, potong.shape[0]]], [], allowlist=huruf)
        return (r[0][1].strip().upper(), float(r[0][2])) if r else ("", 0.0)

    def gol_darah(self, kartu, baris):
        """Isinya hanya boleh dari BAKU. Tanda - terlalu tipis untuk OCR biasa, jadi dibaca khusus."""
        kanan = [p for p in baris["isi"] if p["x0"] > .45 * W]
        label = next((p for p in kanan if _mirip(_huruf(p["teks"])[:8], "GOLDARAH") > .6), None)
        if label:
            t = label["teks"].upper(); m = re.search(r"DA?R\w{0,2}H?", t)
            akhir = m.end() if m else min(len(t), 10)
            kotak = [label["x0"] + (label["x1"] - label["x0"]) * akhir / len(t), label["y0"] - 2, .735 * W, label["y1"] + 4]
        else:
            y = baris["isi"][0]; kotak = [.63 * W, y["y0"] - 2, .735 * W, y["y1"] + 4]
        teks, yakin = self.sebaris(kartu, kotak, "ABO80-+: ")
        nilai = re.sub(r"-+", "-", teks.replace(" ", "").split(":")[-1]).translate(MIRIP_GOL)
        if nilai in BAKU["gol_darah"]:
            return dict(nilai=nilai, yakin=yakin, kotak=kotak, cek="" if label and (yakin > .4 or len(nilai) > 1) else "Kurang jelas, cocokkan dengan kartu")
        x0, y0, x1, y1 = (int(v) for v in kotak)
        c = cv2.cvtColor(kartu, cv2.COLOR_RGB2GRAY)[y0 + 6:y1 - 4, x0 + 16:x1]
        tinta = float((c < .55 * c.max()).mean()) if c.size else 0
        if not nilai and .004 < tinta < .03: return dict(nilai="-", yakin=yakin, kotak=kotak, cek="Tampaknya tanda -, cocokkan dengan kartu")
        return dict(nilai="", yakin=0, kotak=kotak, cek=(f"Terbaca {nilai}, bukan golongan darah. " if nilai else "Tidak terbaca. ") + "Pilih dari daftar")

    # 3. Semua langkah ------------------------------------------------------
    def baca(self, img, putar=None):
        """img RGB. `putar` (0/90/180/270) memaksa arah kartu, None berarti dicari sendiri."""
        sudut, jumlah = self.cari(img)
        ada = sudut is not None
        if not ada:
            t, l = img.shape[:2]
            sudut = np.float32([[0, 0], [l, 0], [l, t], [0, t]])
        if _panjang(sudut[0], sudut[1]) < _panjang(sudut[1], sudut[2]):
            sudut = np.roll(sudut, -1, 0)                  # sisi panjang selalu jadi sisi atas atau bawah
        # Bentuk kartu tidak memberi tahu mana sisi atas. Coba tiap arah, pilih yang label KTP-nya terbaca.
        # 90 dan 270 hanya perlu kalau kartunya tidak ketemu atau bentuknya nyaris persegi.
        terbaik, jelas = None, ada and _panjang(sudut[0], sudut[1]) > 1.25 * _panjang(sudut[1], sudut[2])
        for arah in ([putar] if putar is not None else [0, 180] if jelas else [0, 180, 90, 270]):
            s = np.roll(sudut, -(arah // 90), 0)
            kartu = cv2.warpPerspective(img, cv2.getPerspectiveTransform(s, np.float32([[0, 0], [W, 0], [W, H], [0, H]])),
                                        (W, H), flags=cv2.INTER_CUBIC)
            baris = _baris(self.teks(kartu))
            cocok = _cocokkan(baris)
            if terbaik is None or len(cocok) > len(terbaik["cocok"]):
                terbaik = dict(kartu=kartu, baris=baris, cocok=cocok, sudut=s, arah=arah)
            if len(cocok) >= 6: break
        isi = _uraikan(terbaik["baris"], terbaik["cocok"])
        if "nik" in isi:
            angka, yakin = self.nik(terbaik["kartu"], isi["nik"]["kotak"])
            lama = isi["nik"]["nilai"]
            if len(angka) == 16 or len(lama) != 16:
                nilai, cek = _rapikan("nik", angka or lama)
                isi["nik"].update(nilai=nilai, yakin=yakin, cek=cek or (f"Bacaan lain: {lama}" if len(lama) == 16 and lama != nilai else ""))
        if "jenis_kelamin" in terbaik["cocok"]:
            isi["gol_darah"] = self.gol_darah(terbaik["kartu"], terbaik["baris"][terbaik["cocok"]["jenis_kelamin"][0]])
        kiri = float(np.median([isi[k]["kotak"][0] for k in terbaik["cocok"] if k in isi])) if len(terbaik["cocok"]) >= 3 else W
        for k in ("nama", "alamat"):       # tidak punya daftar pembanding, jadi dibaca dua kali
            if k not in isi or "baris2" in isi[k]: continue
            x0, y0, x1, y1 = isi[k]["kotak"]
            lagi = _rapikan(k, self.sebaris(terbaik["kartu"], [min(x0, kiri) - 6, y0 - 3, x1 + 8, y1 + 3])[0].strip(" :;.,-|"))[0]
            padat = lambda t: re.sub(r"[^A-Z0-9/]", "", t)
            if padat(lagi) != padat(isi[k]["nilai"]): isi[k]["cek"] = f"Bacaan kedua berbeda: {lagi or 'kosong'}"
        s = terbaik["sudut"]
        lebar = min(_panjang(s[0], s[1]), _panjang(s[3], s[2]))
        atas = (s[1] + s[2] - s[0] - s[3])                  # arah kiri ke kanan kartu di foto asli
        return dict(kartu=terbaik["kartu"], sudut=s, ketemu=ada, jumlah=jumlah, arah=terbaik["arah"], lebar=int(lebar),
                    miring=float(np.degrees(np.arctan2(atas[1], atas[0]))), label=len(terbaik["cocok"]), isi=_periksa(isi))


# Geometri ------------------------------------------------------------------
_panjang = lambda a, b: float(np.linalg.norm(np.subtract(a, b)))


def _kontur(peta):
    k = cv2.findContours((peta > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return sorted((c for c in k if cv2.contourArea(c) > .004 * peta.size), key=cv2.contourArea, reverse=True)


def _segi_empat(kontur):
    """Cocokkan garis ke tiap sisi lalu potongkan, jadi sudut yang membulat di peta tidak ikut terpotong."""
    p = cv2.convexHull(kontur)[:, 0].astype(np.float32)
    kotak = cv2.boxPoints(cv2.minAreaRect(p))
    tepi = kontur[:, 0].astype(np.float32)
    garis = []
    for i in range(4):
        a, b = kotak[i], kotak[(i + 1) % 4]
        n = _panjang(a, b); arah = (b - a) / n
        sepanjang = (tepi - a) @ arah / n
        jarak = np.abs((tepi - a) @ np.float32([-arah[1], arah[0]]))
        tinggi = _panjang(b, kotak[(i + 2) % 4])
        dekat = tepi[(sepanjang > .2) & (sepanjang < .8) & (jarak < .2 * tinggi)]
        if len(dekat) < 8: return _urut(kotak)
        vx, vy, x, y = cv2.fitLine(dekat, cv2.DIST_HUBER, 0, .01, .01).ravel()
        garis.append(np.cross([x, y, 1], [x + vx, y + vy, 1]))
    q = []
    for i in range(4):
        t = np.cross(garis[i - 1], garis[i])
        if abs(t[2]) < 1e-6: return _urut(kotak)
        q.append(t[:2] / t[2])
    q = np.float32(q); q = q.mean(0) + (q - q.mean(0)) * 1.012       # sedikit longgar supaya tepi kartu tidak terpotong
    luas = cv2.contourArea(q) / max(1, cv2.contourArea(p))
    return _urut(q if cv2.isContourConvex(q) and .85 < luas < 1.25 else kotak)


def _urut(q):
    """Searah jarum jam. Tetap benar di sudut 45 derajat, tidak seperti cara jumlah dan selisih x-y."""
    q = np.float32(q); c = q - q.mean(0)
    return q[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]


# Mengurai teks -------------------------------------------------------------
_huruf = lambda t: re.sub(r"[^A-Z]", "", t.upper())
_mirip = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()


def _baris(potongan):
    if not potongan: return []
    x, y = (np.array([(p[a + "0"] + p[a + "1"]) / 2 for p in potongan]) for a in "xy")
    def renggang(m):                   # makin kecil, makin sejajar label kiri dengan isi di kanannya
        j = np.abs((y - m * x)[:, None] - (y - m * x)[None])
        j[np.abs(x[:, None] - x[None]) < .12 * W] = 40        # hanya bandingkan kolom yang berbeda
        return np.minimum(j.min(1), 40).sum()
    m = min(np.linspace(-.05, .05, 41), key=lambda m: (round(renggang(m)), abs(m)))
    baris = []
    for y, p in sorted(zip(y - m * x, potongan), key=lambda t: t[0]):
        if baris and abs(y - baris[-1]["y"]) < 18: baris[-1]["isi"].append(p)
        else: baris.append(dict(y=y, isi=[p]))
    for b in baris: b["isi"].sort(key=lambda p: p["x0"])
    return baris


def _cocokkan(baris):
    """Label mana ada di baris mana: {kunci: (indeks baris, jumlah huruf label)}."""
    calon = []
    for i, b in enumerate(baris):
        kiri = _huruf("".join(p["teks"] for p in b["isi"] if p["x0"] < .3 * W))
        for k, label, _ in BARIS:
            L = _huruf(label)
            skor, _, n = max((_mirip(kiri[:n], L), -abs(n - len(L)), n) for n in range(max(2, len(L) - 1), len(L) + 2))
            if skor >= (.8 if len(L) < 5 else .7): calon.append((skor, k, i, n))
    hasil, dipakai = {}, set()
    for skor, k, i, n in sorted(calon, reverse=True):
        if k not in hasil and i not in dipakai: hasil[k] = (i, n); dipakai.add(i)
    return hasil


def _nilai(b, n_label=0, batas=.6):
    """Gabungkan teks di kanan label. Potongan yang memuat label sekaligus isi ikut dibelah."""
    teks, pakai = [], []
    for p in b["isi"]:
        if p["x0"] > batas * W: continue
        t = p["teks"]
        if n_label > 0 and p["x0"] < .3 * W:
            j = 0
            while j < len(t) and n_label > 0:
                n_label = 0 if t[j] == ":" else n_label - t[j].isalpha(); j += 1
            t = t[j:]
        elif p["x1"] < .24 * W: continue                      # sisa label
        t = t.strip(" :;.,-|")
        if t: teks.append(t); pakai.append(p)
    if not teks: return None
    return dict(nilai=" ".join(teks).upper(), yakin=min(p["yakin"] for p in pakai),
                kotak=[max(min(p["x0"] for p in pakai), .23 * W), min(p["y0"] for p in pakai), max(p["x1"] for p in pakai), max(p["y1"] for p in pakai)])


def _uraikan(baris, cocok):
    isi = {}
    for k, (i, n) in cocok.items():
        if v := _nilai(baris[i], n, BATAS_KANAN.get(k, .6)): isi[k] = v
    terpakai = {i for i, _ in cocok.values()}
    pos = {k: y for k, _, y in BARIS}
    if len(cocok) >= 3:                # label buram atau isinya di baris lain: perkirakan dari label yang terbaca
        a, b = np.polyfit([pos[k] for k in cocok], [baris[i]["y"] for i, _ in cocok.values()], 1)
        for k, _, y in BARIS:
            if k in isi: continue
            dekat = [(abs(baris[i]["y"] - (a * y + b)), i) for i in range(len(baris)) if i not in terpakai]
            if dekat and min(dekat)[0] < .022 * H and (v := _nilai(baris[min(dekat)[1]], 0, BATAS_KANAN.get(k, .6))):
                isi[k] = v; terpakai.add(min(dekat)[1])
    if "alamat" in cocok and "rt_rw" in cocok:                # alamat dua baris
        for i in range(cocok["alamat"][0] + 1, cocok["rt_rw"][0]):
            if i not in terpakai and "alamat" in isi and (v := _nilai(baris[i])):
                isi["alamat"]["nilai"] += " " + v["nilai"]; isi["alamat"]["baris2"] = True
    akhir = baris[cocok["nik"][0]]["y"] if "nik" in cocok else .16 * H
    for b in baris:                    # kepala kartu
        if b["y"] >= akhir - 12: break
        t = " ".join(p["teks"] for p in b["isi"]).upper().strip(" :.")
        k = "provinsi" if _mirip(_huruf(t)[:8], "PROVINSI") > .6 else "kab_kota"
        if len(_huruf(t)) > 4 and k not in isi:
            p = b["isi"]
            isi[k] = dict(nilai=re.sub(r"^PROV\w*\s*", "", t) if k == "provinsi" else t, yakin=min(q["yakin"] for q in p),
                          kotak=[p[0]["x0"], min(q["y0"] for q in p), p[-1]["x1"], max(q["y1"] for q in p)])
    for k, v in isi.items(): v["nilai"], v["cek"] = _rapikan(k, v["nilai"])
    _wilayah(isi)
    return isi


def _rapikan(k, v):
    """Kembalikan (nilai, catatan). Catatan kosong berarti tidak ada alasan untuk ragu."""
    aneh = "Bentuknya tidak sesuai"
    if k == "nik":
        v = re.sub(r"\D", "", v.translate(MIRIP_ANGKA)); return v, "" if len(v) == 16 else f"Terbaca {len(v)} angka, seharusnya 16"
    if k == "rt_rw":
        m = re.fullmatch(r"(\d{3})\D+(\d{3})", v.translate(MIRIP_ANGKA)); return ("/".join(m.groups()), "") if m else (v, aneh)
    if k == "tempat_tgl_lahir":
        m = re.search(r"([\dOILSB]{2})\W*([\dOILSB]{2})\W*([\dOILSB]{4})\W*$", v)
        if not m: return v, aneh
        tgl = "-".join(x.translate(MIRIP_ANGKA) for x in m.groups())
        return f"{v[:m.start()].strip(' ,.-;:')}, {tgl}", "" if _tanggal(tgl) else aneh
    if k == "alamat":                  # garis miring sering terbaca I, L, atau |, titik terbaca titik dua
        v = re.sub(r"(?<=[A-Z]):", ".", v)
        b = re.sub(r"\s*[|\\!]\s*", "/", v)
        b = re.sub(r"(?<=\d)[IL](?=\d)", "/", b)               # 12I5 -> 12/5
        b = re.sub(r"(?<=\d)L(?=[IVX]+\b)", "/", b)           # 7LI -> 7/I
        b = re.sub(r"\b(BLOK|BLK)(\.?\s*[A-Z]{1,2})[IL](?=\d)", r"\1\2/", b)               # BLOK BL8 -> BLOK B/8
        b = re.sub(r"(?<=[/ ])(?=[IVX]*L)[IVXL]{2,}\b", lambda m: m[0].replace("L", "I"), b)      # 1/LL -> 1/II
        return b, "" if b == v else f"Terbaca {v}, tanda / atau angka romawi diperkirakan"
    if k == "berlaku_hingga" and (m := re.search(r"(\d{2})\W*(\d{2})\W*(\d{4})", v)):
        t = "-".join(m.groups()); return t, "" if _tanggal(t) else aneh
    if k in BAKU or k == "pekerjaan":
        rapat = lambda t: re.sub(r"[^A-Z]", "", t)
        skor, b = max((_mirip(rapat(v), rapat(b)) if rapat(v) else 0, b) for b in BAKU.get(k, PEKERJAAN))
        if skor == 1 or v.replace("I", "/") == b.replace("I", "/"): return b, ""
        if k == "pekerjaan": return (b, f"Dibetulkan dari {v}") if skor > .9 else (v, "")
        if skor >= .6: return b, f"Terbaca {v}, cocokkan dengan kartu"
        return ("" if k in PILIHAN else v), f"Terbaca {v}. " + ("Pilih dari daftar" if k in PILIHAN else aneh)
    return v, "Nama biasanya tidak memuat angka" if k == "nama" and re.search(r"\d", v) else ""


def _daftar_wilayah():
    """{kode induk: [(nama, kode)]} dari Kepmendagri 300.2.2-2430 Tahun 2025, lewat github.com/cahyadsn/wilayah (MIT)."""
    anak = defaultdict(list)
    with gzip.open(Path(__file__).with_name("wilayah.csv.gz"), "rt", encoding="utf-8") as f:
        for b in f:
            kode, nama = b.rstrip("\n").split(";")
            n = len(kode); induk = kode[:{2: 0, 4: 2, 6: 4}.get(n, 6)]
            anak[induk].append((nama, kode))
            if "ADMINISTRASI " in nama: anak[induk].append((nama.split("ADMINISTRASI ")[1], kode))      # JAKARTA SELATAN
    anak[""] += [("DKI JAKARTA", "31"), ("DI YOGYAKARTA", "34")]
    return anak


WILAYAH = _daftar_wilayah()


def _wilayah(isi):
    """Cocokkan provinsi sampai kelurahan di dalam induknya. Hanya salah baca kecil yang dibetulkan, dan selalu diberi catatan."""
    rapat = lambda t: re.sub(r"[^A-Z0-9]", "", t)
    angka = lambda t: re.sub(r"\D", "", t)
    induk = ""
    for k in ("provinsi", "kab_kota", "kecamatan", "kel_desa"):
        if k not in isi: induk = None; continue
        v = isi[k]["nilai"]
        if induk is None: isi[k]["cek"] = "Belum bisa dicocokkan dengan daftar wilayah"; continue
        nama = defaultdict(set)
        for n, kode in WILAYAH[induk]: nama[n].add(kode)
        urut = sorted(((_mirip(rapat(v), rapat(n)), n) for n in nama), reverse=True)
        skor, b = urut[0] if urut else (0, "")
        kedua = urut[1][0] if len(urut) > 1 else 0
        if skor < .8 or skor < 1 and (skor - kedua < .06 or angka(b) and angka(v) and angka(b) != angka(v)):
            isi[k]["cek"] = "Tidak ada di daftar wilayah, cocokkan dengan kartu"; induk = None; continue
        isi[k]["nilai"] = b
        if skor < 1: isi[k]["cek"] = f"Dibetulkan dari {v} memakai daftar wilayah"
        induk = next(iter(nama[b])) if len(nama[b]) == 1 else None


def _tanggal(t):
    try: h, b, th = map(int, t.split("-")); return date(th, b, h)
    except ValueError: return None


def _periksa(isi):
    """Pastikan tiap isian yang meragukan punya alasan. NIK memuat tanggal lahir, tanggal ditambah 40 untuk perempuan."""
    for k in URUTAN:
        v = isi.setdefault(k, dict(nilai="", yakin=0, kotak=None))
        if not v["nilai"]: v["cek"] = v.get("cek") or "Tidak terbaca"
        else: v["cek"] = v.get("cek") or ("Tulisannya kurang jelas" if v["yakin"] < (.6 if k == "rt_rw" else .4) else "")
    nik, t = isi["nik"], _tanggal(isi["tempat_tgl_lahir"]["nilai"][-10:])
    jk = isi["jenis_kelamin"]["nilai"]
    if len(nik["nilai"]) == 16 and t and jk:
        cocok = nik["nilai"][6:12] == f"{t.day + 40 * (jk == 'PEREMPUAN'):02d}{t:%m%y}"
        nik["cocok"] = cocok and not nik["cek"]
        if not cocok: nik["cek"] = "Tidak cocok dengan tanggal lahir atau jenis kelamin"
    return isi
