"""Kartu contoh fiktif untuk demo dan tes. Bukan tiruan KTP: tanpa lambang, tanpa foto, NIK nol."""
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

ISI = [("NIK", "0000000101900001"), ("Nama", "WARGA CONTOH"), ("Tempat/Tgl Lahir", "BANDUNG, 01-01-1990"),
       ("Jenis Kelamin", "LAKI-LAKI"), ("Alamat", "JL. CONTOH NO. 12"), ("RT/RW", "003/004"),
       ("Kel/Desa", "DAGO"), ("Kecamatan", "COBLONG"), ("Agama", "ISLAM"),
       ("Status Perkawinan", "BELUM KAWIN"), ("Pekerjaan", "PELAJAR/MAHASISWA"),
       ("Kewarganegaraan", "WNI"), ("Berlaku Hingga", "SEUMUR HIDUP")]


def _huruf(px):
    for nama in ("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try: return ImageFont.truetype(nama, px)
        except OSError: pass
    return ImageFont.load_default(px)


def kartu(gol="O", **ganti):
    """Gambar kartu contoh 1284 x 810 (RGB). `ganti` mengganti isian, misalnya Alamat="..."."""
    k = Image.new("RGB", (1284, 810), (168, 208, 226)); d = ImageDraw.Draw(k)
    for i in range(-810, 1284, 46): d.line([(i, 810), (i + 810, 0)], fill=(178, 215, 231), width=14)
    tinta, f = (24, 32, 44), _huruf(27)
    for y, t in ((18, "PROVINSI " + ganti.get("Provinsi", "JAWA BARAT")), (56, ganti.get("Kota", "KOTA BANDUNG"))):
        d.text((642, y), t, fill=tinta, font=_huruf(34), anchor="ma")
    for i, (label, isi) in enumerate(ISI):
        isi = ganti.get(label, isi)
        y = 122 if i == 0 else 158 + i * 37
        h = _huruf(42) if i == 0 else f
        d.text((45, y), label, fill=tinta, font=h); d.text((314, y), ": " + isi, fill=tinta, font=h)
        if label == "Jenis Kelamin": d.text((609, y), "Gol. Darah", fill=tinta, font=f); d.text((780, y), ": " + gol, fill=tinta, font=f)      # letaknya mengikuti KTP asli
    d.rectangle((868, 160, 1196, 560), fill=(190, 40, 48))
    d.text((1032, 360), "FOTO\nCONTOH", fill="white", font=_huruf(40), anchor="mm", align="center")
    d.text((1032, 590), "BANDUNG\n01-01-2020", fill=tinta, font=f, anchor="ma", align="center")
    d.text((642, 735), "KARTU CONTOH, BUKAN IDENTITAS", fill=(150, 30, 38), font=_huruf(36), anchor="ma")
    return np.array(k)


def foto(sudut=0, lebar_kartu=900, miring=0.0, benih=0, **isian):
    """Simulasikan foto: kartu diputar `sudut` derajat di atas meja. `lebar_kartu` dalam piksel."""
    r = np.random.default_rng(benih); k = kartu(**isian); h, w = k.shape[:2]
    sisi = 1400
    meja = cv2.resize(r.integers(70, 130, (7, 7, 1), np.uint8), (sisi, sisi), interpolation=cv2.INTER_CUBIC)
    meja = np.clip(meja[..., None] * np.array([1.0, .82, .66]) + r.normal(0, 4, (sisi, sisi, 1)), 0, 255)
    a, s = np.deg2rad(sudut), lebar_kartu / w
    p = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 * s
    p = p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + sisi / 2
    p += r.uniform(-1, 1, (4, 2)) * miring * lebar_kartu
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(p))
    m = cv2.warpPerspective(np.ones((h, w), np.float32), M, (sisi, sisi), flags=cv2.INTER_AREA)[..., None]
    f = meja * (1 - m) + cv2.warpPerspective(cv2.GaussianBlur(k, (0, 0), max(.1, .45 / s)), M, (sisi, sisi)) * m
    f = f * np.linspace(.82, 1.06, sisi)[None, :, None] + r.normal(0, 3, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8)
