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
TAJAM_MIN = 4                          # di bawah ini tulisan biasanya tidak terbaca (kartu asli: 2 gagal, 8 dan 21 terbaca)
BUANG = " :;.,-|'\"{}"                  # titik dua yang salah baca di tepi isian
LEBAR_MIN = 450                        # lebar kartu di foto asli (piksel) supaya huruf masih terbaca
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# kunci, label di kartu, posisi baris (pecahan tinggi kartu, dari notebook awal)
BARIS = [("nik", "NIK", .188), ("nama", "Nama", .262), ("tempat_tgl_lahir", "Tempat/Tgl Lahir", .317),
         ("jenis_kelamin", "Jenis Kelamin", .363), ("alamat", "Alamat", .407), ("rt_rw", "RT/RW", .451),
         ("kel_desa", "Kel/Desa", .495), ("kecamatan", "Kecamatan", .542), ("agama", "Agama", .588),
         ("status_perkawinan", "Status Perkawinan", .634), ("pekerjaan", "Pekerjaan", .681),
         ("kewarganegaraan", "Kewarganegaraan", .727), ("berlaku_hingga", "Berlaku Hingga", .787)]
# label di layar dan CSV. Label di BARIS tetap bahasa Indonesia karena dicocokkan dengan tulisan di kartu
LABEL = {"nik": "NIK", "nama": "Name", "tempat_tgl_lahir": "Place and date of birth", "jenis_kelamin": "Sex", "gol_darah": "Blood type",
         "alamat": "Address", "rt_rw": "RT/RW", "kel_desa": "Village (Kel/Desa)", "kecamatan": "District (Kecamatan)", "agama": "Religion",
         "status_perkawinan": "Marital status", "kewarganegaraan": "Nationality", "pekerjaan": "Occupation", "berlaku_hingga": "Valid until"}
URUTAN = ["nik", "nama", "tempat_tgl_lahir", "jenis_kelamin", "gol_darah", "alamat", "rt_rw", "kel_desa", "kecamatan", "agama",
          "status_perkawinan", "kewarganegaraan", "pekerjaan", "berlaku_hingga"]
BAKU = {"agama": ["ISLAM", "KRISTEN", "KATHOLIK", "KATOLIK", "HINDU", "BUDDHA", "BUDHA", "KONGHUCU",
                  "KEPERCAYAAN TERHADAP TUHAN YME"],
        "jenis_kelamin": ["LAKI-LAKI", "PEREMPUAN"],
        "status_perkawinan": ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"],
        "kewarganegaraan": ["WNI", "WNA"], "berlaku_hingga": ["SEUMUR HIDUP"], "gol_darah": ["-", "A", "B", "AB", "O", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]}
PILIHAN = {k: v for k, v in BAKU.items() if k != "berlaku_hingga"}      # isian yang hanya boleh dari daftar
PEKERJAAN = ["BELUM/TIDAK BEKERJA", "MENGURUS RUMAH TANGGA", "PELAJAR/MAHASISWA", "PEGAWAI NEGERI SIPIL", "KARYAWAN SWASTA",
             "KARYAWAN HONORER", "KARYAWAN BUMN", "KARYAWAN BUMD", "BURUH HARIAN LEPAS", "BURUH TANI/PERKEBUNAN",
             "BURUH NELAYAN/PERIKANAN", "NELAYAN/PERIKANAN", "PETANI/PEKEBUN", "TENTARA NASIONAL INDONESIA", "KEPOLISIAN RI", "WIRASWASTA", "PEDAGANG", "PENSIUNAN"]
KIRI, KANAN = .235, .49                # kolom isian, pecahan lebar kartu. Di kanannya ada gol. darah dan pasfoto
BATAS_KANAN = {"jenis_kelamin": .46, "nama": .6, "tempat_tgl_lahir": .6, "alamat": .6}       # isian yang boleh lebih panjang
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
    def teks(self, kartu, skala=1.0):
        l, a, b = cv2.split(cv2.cvtColor(kartu, cv2.COLOR_RGB2LAB))
        l = cv2.createCLAHE(1.8, (8, 8)).apply(l)
        kartu = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
        if skala != 1: kartu = cv2.resize(kartu, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
        return [dict(x0=min(p[0] for p in k) / skala, y0=min(p[1] for p in k) / skala, x1=max(p[0] for p in k) / skala,
                     y1=max(p[1] for p in k) / skala, teks=t.strip(), yakin=float(c)) for k, t, c in self.ocr.readtext(kartu) if t.strip()]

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

    def gol_darah(self, kartu, x_label, y0, y1):
        """Cari tinta di kanan tulisan "Darah". Kalau tidak ada yang setinggi huruf berarti tanda -, selain itu dibaca sebagai huruf."""
        atas = max(0, int(y0) - 4)
        g = cv2.cvtColor(kartu, cv2.COLOR_RGB2GRAY)[atas:int(y1) + 5]
        tinta = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        batas = .5 * np.percentile(tinta[:, int(x_label - .1 * W):int(x_label)], 97)
        _, _, st, _ = cv2.connectedComponentsWithStats((tinta > batas).astype(np.uint8))
        bagian = [(x, x + w, t) for x, _, w, t, _ in st[1:] if w >= 4]
        huruf = [t for a, b, t in bagian if x_label - .11 * W < a and b < x_label + 6]
        tinggi = float(np.median(huruf)) if huruf else 20.0
        isian = [(a, b) for a, b, t in bagian if a > x_label + 8 and b < .675 * W and .55 * tinggi < t < 1.7 * tinggi and b - a < .05 * W]
        if not isian: return dict(nilai="-", yakin=1, kotak=[x_label + .02 * W, y0 - 4, .66 * W, y1 + 5], cek="")
        kiri = min(a for a, _ in isian)
        kanan = max(b for _, b in isian)
        rhesus = [b for a, b, t in bagian if kanan < a < kanan + .015 * W and b < .672 * W and t < .75 * tinggi and b - a > .3 * tinggi]
        kotak = [kiri - 7, y0 - 4, max([kanan, *rhesus]) + 5, y1 + 5]
        suara = defaultdict(float)         # tiga potongan dengan ruang berbeda, pilih yang paling disepakati
        for a, b in ((7, .012), (9, .022), (5, .03)):
            teks, yakin = self.sebaris(kartu, [kiri - a, y0 - 4, min(max([kanan, *rhesus]) + b * W, .672 * W), y1 + 5], "ABO80-+")
            m = re.search(r"(AB|A|B|O)([+-]?)", re.sub(r"(.)\1+", r"\1", teks.replace(" ", "").translate(MIRIP_GOL)))
            if m: suara[m[0] if rhesus else m[1]] += yakin / 3
        if not suara: return dict(nilai="", yakin=0, kotak=kotak, cek="Not readable, select from the list")
        nilai = max(suara, key=suara.get)
        return dict(nilai=nilai, yakin=suara[nilai], kotak=kotak, cek="" if suara[nilai] > .6 else "Unclear, compare with the card")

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
            skor = (len(cocok), sum(p["yakin"] for b in baris for p in b["isi"]))
            if terbaik is None or skor > terbaik["skor"]:
                terbaik = dict(kartu=kartu, baris=baris, cocok=cocok, sudut=s, arah=arah, skor=skor)
            if len(cocok) >= 6: break
        kartu, isi = terbaik["kartu"], _uraikan(terbaik["baris"], terbaik["cocok"])
        # Ukuran 856 x 540 kadang lebih tepat. Hanya dibaca kalau bacaan pertama ada yang kosong atau meragukan, supaya cepat.
        yakin = all(k in isi and not isi[k]["cek"] and isi[k]["yakin"] > .5 for k, _, _ in BARIS)
        kedua = [] if yakin else _baris(self.teks(kartu, 2 / 3))
        mutu = lambda v: ("label" in v, not v["cek"], v["yakin"])      # yang labelnya terbaca lebih dipercaya daripada perkiraan posisi
        lain = _uraikan(kedua, _cocokkan(kedua))
        for k, v in lain.items():
            if k not in isi: isi[k] = v
            elif mutu(v) > mutu(isi[k]): isi[k], lain[k] = v, isi[k]
        if "nik" in isi:
            angka, yakin = self.nik(kartu, isi["nik"]["kotak"])
            lama = isi["nik"]["nilai"]
            if len(angka) == 16 or len(lama) != 16:
                nilai, cek = _rapikan("nik", angka or lama)
                isi["nik"].update(nilai=nilai, yakin=yakin, cek=cek or (f"Other reading: {lama}" if len(lama) == 16 and lama != nilai else ""))
        if "rt_rw" in isi and (isi["rt_rw"]["cek"] or isi["rt_rw"]["yakin"] < .6):
            x0, y0, x1, y1 = isi["rt_rw"]["kotak"]
            teks, yakin = self.sebaris(kartu, [x0 - 6, y0 - 3, x1 + 8, y1 + 3], "0123456789/")
            nilai, cek = _rapikan("rt_rw", teks)
            if not cek: isi["rt_rw"].update(nilai=nilai, yakin=yakin, cek="")
        if "jenis_kelamin" in isi:
            _, y0, _, y1 = isi["jenis_kelamin"]["kotak"]
            label = [p for b in terbaik["baris"] + kedua for p in b["isi"]
                     if .4 * W < p["x0"] < .56 * W and abs(p["y0"] + p["y1"] - y0 - y1) < 50 and _mirip(_huruf(p["teks"])[:8], "GOLDARAH") > .5]
            x_label = .59 * W
            if label:                      # letaknya bisa bergeser kalau kartu belum benar-benar lurus
                p = label[0]; y0, y1, t = p["y0"], p["y1"], p["teks"].upper()
                m = re.search(r"D\w{2,4}", t[2:])
                x_label = p["x0"] + (p["x1"] - p["x0"]) * (m.end() + 2 if m else min(len(t), 10)) / len(t)
            isi["gol_darah"] = self.gol_darah(kartu, x_label, y0, y1)
        kiri = float(np.median([isi[k]["kotak"][0] for k in terbaik["cocok"] if k in isi] or [W]))
        for k in ("nama", "alamat"):       # tidak punya daftar pembanding: pilih yang paling disepakati dari tiga bacaan
            if k not in isi or "baris2" in isi[k]: continue
            x0, y0, x1, y1 = isi[k]["kotak"]
            teks, yakin = self.sebaris(kartu, [min(x0, kiri) - 6, y0 - 3, x1 + 8, y1 + 3])
            nilai, cek = _rapikan(k, teks.strip(BUANG))
            calon = [isi[k], *([lain[k]] if k in lain else []), dict(nilai=nilai, yakin=yakin, cek=cek)]
            padat = lambda t: re.sub(r"[^A-Z0-9/]", "", t)
            setuju = lambda v: sum(_mirip(padat(v["nilai"]), padat(u["nilai"])) for u in calon) + .5 * v["yakin"]
            pilih = max((v for v in calon if v["nilai"]), key=setuju, default=isi[k])
            beda = all(padat(u["nilai"]) != padat(pilih["nilai"]) for u in calon if u is not pilih)
            isi[k].update(nilai=pilih["nilai"], yakin=pilih["yakin"], cek=pilih["cek"] or ("The text is unclear" if beda and pilih["yakin"] < .6 else ""))
        _wilayah(isi)
        s = terbaik["sudut"]
        lebar = min(_panjang(s[0], s[1]), _panjang(s[3], s[2]))
        atas = (s[1] + s[2] - s[0] - s[3])                  # arah kiri ke kanan kartu di foto asli
        tajam, silau = _mutu(kartu)
        return dict(tajam=tajam, silau=silau, kartu=terbaik["kartu"], sudut=s, ketemu=ada, jumlah=jumlah, arah=terbaik["arah"], lebar=int(lebar),
                    miring=float(np.degrees(np.arctan2(atas[1], atas[0]))), label=len(terbaik["cocok"]), isi=_periksa(isi))


def _mutu(kartu):
    """Ketajaman (varians Laplacian dibagi kontras) dan bagian yang silau, di area tulisan. Idenya dari docuSnap (MIT) dan iApp eKYC SDK (Apache-2.0)."""
    g = cv2.resize(cv2.cvtColor(kartu, cv2.COLOR_RGB2GRAY), (856, 540), interpolation=cv2.INTER_AREA)[60:470, 30:560]
    return float(cv2.Laplacian(g, cv2.CV_64F).var() / max(1, g.std() ** 2) * 100), float((g > 248).mean())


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
    potongan = [p for p in potongan if p["x0"] < .65 * W]        # kolom pasfoto, kota, dan tanggal terbit tidak dipakai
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
    if len(hasil) < 3: return hasil    # label yang barisnya tidak wajar berarti salah kenal, misalnya potongan ALAMAT dikira NAMA
    pos = {k: y for k, _, y in BARIS}
    geser = {k: baris[i]["y"] / H - pos[k] for k, (i, _) in hasil.items()}
    tengah = float(np.median(list(geser.values())))
    return {k: v for k, v in hasil.items() if abs(geser[k] - tengah) < .04}


def _nilai(b, n_label=0, batas=KANAN):
    """Gabungkan teks di kolom isian. Potongan yang memuat label sekaligus isi dibelah di dekat batas kolomnya."""
    teks, pakai = [], []
    for p in b["isi"]:
        t = p["teks"]
        if p["x0"] > batas * W or p["x1"] < (KIRI + .015) * W: continue
        if p["x0"] < (KIRI - .025) * W:
            tengah = len(t) * (.25 * W - p["x0"]) / (p["x1"] - p["x0"])
            celah = [m.end() for m in re.finditer(r"[:;]\s*|\s+", t)]
            huruf = [i + 1 for i, c in enumerate(t) if c.isalpha()]
            if n_label and len(huruf) >= n_label: celah.append(huruf[n_label - 1])
            if not celah: continue
            t = t[min(celah, key=lambda c: abs(c - tengah)):]
        t = t.strip(BUANG)
        if t: teks.append(t); pakai.append(p)
    if not teks: return None
    return dict(nilai=" ".join(teks).upper(), yakin=min(p["yakin"] for p in pakai),
                kotak=[max(min(p["x0"] for p in pakai), KIRI * W), min(p["y0"] for p in pakai), max(p["x1"] for p in pakai), max(p["y1"] for p in pakai)])


def _uraikan(baris, cocok):
    isi = {}
    for k, (i, n) in cocok.items():
        if v := _nilai(baris[i], n, BATAS_KANAN.get(k, KANAN)): isi[k] = dict(v, label=True)
    terpakai = {i for i, _ in cocok.values()}
    pos = {k: y for k, _, y in BARIS}
    # Label buram atau isinya di baris lain: perkirakan dari label yang terbaca, atau dari posisi baku kalau hampir semua label buram.
    a, b = np.polyfit([pos[k] for k in cocok], [baris[i]["y"] for i, _ in cocok.values()], 1) if len(cocok) >= 3 else (H, 0)
    for k, _, y in BARIS:
        if k in isi: continue
        dekat = [(abs(baris[i]["y"] - (a * y + b)), i) for i in range(len(baris)) if i not in terpakai]
        if dekat and min(dekat)[0] < .022 * H and (v := _nilai(baris[min(dekat)[1]], 0, BATAS_KANAN.get(k, KANAN))):
            isi[k] = v; terpakai.add(min(dekat)[1])
    if "alamat" in cocok and "rt_rw" in cocok:                # alamat dua baris
        for i in range(cocok["alamat"][0] + 1, cocok["rt_rw"][0]):
            if i not in terpakai and "alamat" in isi and (v := _nilai(baris[i])):
                isi["alamat"]["nilai"] += " " + v["nilai"]; isi["alamat"]["baris2"] = True
    for k, v in isi.items(): v["nilai"], v["cek"] = _rapikan(k, v["nilai"])
    return isi


def _rapikan(k, v):
    """Kembalikan (nilai, catatan). Catatan kosong berarti tidak ada alasan untuk ragu."""
    aneh = "Unexpected format"
    if k == "nik":
        v = re.sub(r"\D", "", v.translate(MIRIP_ANGKA)); return v, "" if len(v) == 16 else f"Read {len(v)} digits, should be 16"
    if k == "rt_rw":
        m = re.fullmatch(r"([\dOQDILZSGB]{3})[^\dOQDZSGB]?([\dOQDILZSGB]{3})", v.replace(" ", ""))     # garis miringnya boleh hilang
        return ("/".join(m.groups()).translate(MIRIP_ANGKA), "") if m else (v, aneh)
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
        if b != v: return b, f"Read as {v}, the slash or Roman numeral is a guess"
        return v, "There may be a slash here, compare with the card" if re.search(r"\d[IL]{2,}\b|\b[IL]{2,}\d", v) else ""
    if k == "berlaku_hingga" and (m := re.search(r"(\d{2})\W*(\d{2})\W*(\d{4})", v)):
        t = "-".join(m.groups()); return t, "" if _tanggal(t) else aneh
    if k in BAKU or k == "pekerjaan":
        rapat = lambda t: re.sub(r"[^A-Z]", "", t)
        skor, b = max((_mirip(rapat(v), rapat(b)) if rapat(v) else 0, b) for b in BAKU.get(k, PEKERJAAN))
        if skor == 1 or v.replace("I", "/") == b.replace("I", "/"): return b, ""
        if k == "pekerjaan": return (b, f"Corrected from {v}") if skor > .9 else (v, "")
        if skor >= .45: return b, "" if skor >= .75 and k != "status_perkawinan" else f"Read as {v}, compare with the card"
        return ("" if k in PILIHAN else v), f"Read as {v}. " + ("Select from the list" if k in PILIHAN else aneh)
    if k == "nama": v = re.sub(r"(?<=\b[A-Z]),", ".", v)
    return v, "Names do not usually contain digits" if k == "nama" and re.search(r"\d", v) else ""


def _daftar_wilayah():
    """{kode: nama} kecamatan dan {kode kecamatan: [nama]} kelurahan, Kepmendagri 300.2.2-2430 Tahun 2025, github.com/cahyadsn/wilayah (MIT)."""
    kec, kel = {}, defaultdict(list)
    with gzip.open(Path(__file__).with_name("wilayah.csv.gz"), "rt", encoding="utf-8") as f:
        for b in f:
            kode, nama = b.rstrip("\n").split(";")
            if len(kode) == 6: kec[kode] = nama
            elif len(kode) > 6: kel[kode[:6]].append(nama)
    return kec, kel


KECAMATAN, KELURAHAN = _daftar_wilayah()


def _wilayah(isi):
    """Padankan kecamatan dan kelurahan dengan pasangan resmi yang paling mirip. Awalan NIK dipakai sebagai petunjuk, bukan syarat."""
    if not all(isi.get(k, {}).get("nilai") for k in ("kecamatan", "kel_desa")): return
    rapat = lambda t: re.sub(r"[^A-Z0-9]", "", t)
    a, b, nik = rapat(isi["kecamatan"]["nilai"]), rapat(isi["kel_desa"]["nilai"]), isi.get("nik", {}).get("nilai", "")
    dekat = lambda kode: .12 * (nik[:4] == kode[:4]) + .06 * (nik[:6] == kode)
    kec = sorted(((_mirip(a, rapat(n)) + dekat(k), k) for k, n in KECAMATAN.items()), reverse=True)[:25]
    calon = sorted(((s + _mirip(b, rapat(n)), _mirip(a, rapat(KECAMATAN[k])), _mirip(b, rapat(n)), KECAMATAN[k], n)
                    for s, k in kec for n in KELURAHAN[k]), reverse=True)
    if not calon: return
    _, s1, s2, n1, n2 = calon[0]
    lain = next((c for c in calon if c[3:] != (n1, n2)), None)
    if min(s1, s2) >= .65 and s1 + s2 >= 1.45 and (not lain or calon[0][0] - lain[0] > .03):
        isi["kecamatan"]["nilai"], isi["kel_desa"]["nilai"] = n1, n2


def _tanggal(t):
    try: h, b, th = map(int, t.split("-")); return date(th, b, h) if 1900 <= th <= 2100 else None
    except ValueError: return None


def _periksa(isi):
    """Pastikan tiap isian yang meragukan punya alasan. NIK memuat tanggal lahir, tanggal ditambah 40 untuk perempuan."""
    for k in URUTAN:
        v = isi.setdefault(k, dict(nilai="", yakin=0, kotak=None))
        if not v["nilai"]: v["cek"] = v.get("cek") or "Not readable"
        else: v["cek"] = v.get("cek") or ("The text is unclear" if v["yakin"] < .4 and v["nilai"] not in BAKU.get(k, PEKERJAAN) else "")
    for k in ("kel_desa", "kecamatan"): isi[k]["cek"] = ""       # diisi apa adanya sesuai bacaan
    nik, t = isi["nik"], _tanggal(isi["tempat_tgl_lahir"]["nilai"][-10:])
    jk = isi["jenis_kelamin"]["nilai"]
    if len(nik["nilai"]) == 16 and t and jk:
        cocok = nik["nilai"][6:12] == f"{t.day + 40 * (jk == 'PEREMPUAN'):02d}{t:%m%y}"
        nik["cocok"] = cocok and not nik["cek"]
        if not cocok: nik["cek"] = "Does not match the birth date or sex"
    return isi
