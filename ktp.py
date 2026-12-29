"""Baca KTP dari foto: cari kartu, luruskan, temukan letak 13 barisnya, lalu baca tiap baris.

Hanya butuh NumPy dan Pillow. Jaringannya (model/*.onnx) dijalankan pemanggil: ONNX Runtime di Python, ONNX Runtime Web di browser.
Karena itu langkah bacanya ditulis sebagai generator: `hasil = yield nama_model, larik`."""
import base64
import gzip
import io
import re
from collections import defaultdict
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SINI = Path(__file__).parent
Image.MAX_IMAGE_PIXELS = None          # batasnya diperiksa sendiri di buka()
W, H = 1284, 810                       # kanvas kartu yang sudah lurus
TAJAM_MIN = 4                          # di bawah ini tulisan biasanya tidak terbaca
LEBAR_MIN = 300                        # di bawah ini (piksel di foto) hurufnya terlalu kecil untuk diandalkan, jadi lebih banyak isian yang ditandai

URUTAN = ["nik", "nama", "tempat_tgl_lahir", "jenis_kelamin", "gol_darah", "alamat", "rt_rw", "kel_desa", "kecamatan", "agama",
          "status_perkawinan", "kewarganegaraan", "pekerjaan", "berlaku_hingga"]
BARIS = ["nik", "nama", "tempat_tgl_lahir", "jenis_kelamin", "alamat", "rt_rw", "kel_desa", "kecamatan", "agama",
         "status_perkawinan", "pekerjaan", "kewarganegaraan", "berlaku_hingga"]           # urutan di kartu
LABEL = {"nik": "NIK", "nama": "Name", "tempat_tgl_lahir": "Place and date of birth", "jenis_kelamin": "Sex", "gol_darah": "Blood type",
         "alamat": "Address", "rt_rw": "RT/RW", "kel_desa": "Village (Kel/Desa)", "kecamatan": "District (Kecamatan)", "agama": "Religion",
         "status_perkawinan": "Marital status", "kewarganegaraan": "Nationality", "pekerjaan": "Occupation", "berlaku_hingga": "Valid until"}
PILIHAN = {"agama": ["ISLAM", "KRISTEN", "KATHOLIK", "KATOLIK", "HINDU", "BUDDHA", "BUDHA", "KONGHUCU", "KEPERCAYAAN TERHADAP TUHAN YME"],
           "jenis_kelamin": ["LAKI-LAKI", "PEREMPUAN"], "status_perkawinan": ["BELUM KAWIN", "KAWIN", "CERAI HIDUP", "CERAI MATI"],
           "kewarganegaraan": ["WNI", "WNA"], "gol_darah": ["-", "A", "B", "AB", "O", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]}
PEKERJAAN = """BELUM/TIDAK BEKERJA|MENGURUS RUMAH TANGGA|PELAJAR/MAHASISWA|PENSIUNAN|PEGAWAI NEGERI SIPIL|TENTARA NASIONAL INDONESIA|KEPOLISIAN RI|PERDAGANGAN|PETANI/PEKEBUN|PETERNAK|NELAYAN/PERIKANAN|INDUSTRI|KONSTRUKSI|TRANSPORTASI|KARYAWAN SWASTA|KARYAWAN BUMN|KARYAWAN BUMD|KARYAWAN HONORER|BURUH HARIAN LEPAS|BURUH TANI/PERKEBUNAN|BURUH NELAYAN/PERIKANAN|BURUH PETERNAKAN|PEMBANTU RUMAH TANGGA|TUKANG CUKUR|TUKANG LISTRIK|TUKANG BATU|TUKANG KAYU|TUKANG SOL SEPATU|TUKANG LAS/PANDAI BESI|TUKANG JAHIT|TUKANG GIGI|PENATA RIAS|PENATA BUSANA|PENATA RAMBUT|MEKANIK|SENIMAN|TABIB|PARAJI|PERANCANG BUSANA|PENTERJEMAH|IMAM MASJID|PENDETA|PASTOR|WARTAWAN|USTADZ/MUBALIGH|JURU MASAK|PROMOTOR ACARA|ANGGOTA DPR-RI|ANGGOTA DPD|ANGGOTA BPK|BUPATI|WAKIL BUPATI|WALIKOTA|ANGGOTA DPRD PROVINSI|ANGGOTA DPRD KABUPATEN/KOTA|DOSEN|GURU|PILOT|PENGACARA|NOTARIS|ARSITEK|AKUNTAN|KONSULTAN|DOKTER|BIDAN|PERAWAT|APOTEKER|PSIKIATER/PSIKOLOG|PENYIAR TELEVISI|PENYIAR RADIO|PELAUT|PENELITI|SOPIR|PIALANG|PARANORMAL|PEDAGANG|PERANGKAT DESA|KEPALA DESA|BIARAWATI|WIRASWASTA|PEGAWAI SWASTA|SWASTA|WIRAUSAHA|LAINNYA""".split("|")
# Kata yang lazim di nama orang Indonesia. Hanya menang kalau hurufnya di foto memang hampir sama kuat, tidak memaksa nama lain berubah.
NAMA = """ABDUL ABDULLAH ACHMAD ADE ADI ADITYA AGUNG AGUS AGUSTINA AHMAD AISYAH AJENG AKBAR ALAMSYAH ALDI ALFIAN ALI ALIYAH AMALIA AMELIA AMIN AMINAH AMIR ANA
ANDI ANDIKA ANDRE ANGGA ANGGRAINI ANI ANISA ANTON ANWAR APRILIA ARDI ARDIANSYAH ARI ARIEF ARIF ARIS ARYA ASEP ASIH ASTRI ASTUTI AULIA AYU AYUNDA AZIZ
AZIZAH BAGAS BAGUS BAHAR BAHRI BAKRI BAMBANG BASUKI BAYU BENI BIMA BOBBY BUDI BUDIMAN BUDIONO BUNGA BURHAN CAHYA CAHYANI CANDRA CATUR CHRISTIAN CICI
CINDY CITRA DADANG DAHLIA DANI DANIEL DARMAN DARMAWAN DAVID DEDE DEDI DENI DESI DEVI DEWI DIAN DIANA DIDIK DIMAS DINA DINI DITA DJOKO DODI DONI DWI
DWIYANTI EDI EDWARD EFENDI EKA EKO ELISA ELLA ELSA ENDANG ENI ERIK ERNA ERWIN ESTI EVA EVI FAHMI FAISAL FAJAR FARIDA FATIMAH FATMAWATI FAUZI FEBRI
FEBRIANTI FENI FERDI FERI FIKRI FIRDAUS FIRMANSYAH FITRI FITRIANI FRANS GALIH GALUH GILANG GINA GITA GUNAWAN GUNTUR HABIB HADI HAFIZ HAIRUL HALIMAH
HAMDAN HAMID HANA HANDAYANI HANDOKO HANIF HARDI HARI HARTATI HARTONO HARYANTO HASAN HASANAH HASTUTI HENDRA HENDRI HENI HERI HERLINA HERMAN HERMAWAN
HIDAYAT HIDAYATI HUSEIN HUSNA IBRAHIM ICHSAN IDA IDRIS IIN IKA IKHSAN ILHAM IMAM IMRAN INDAH INDRA INDRAWATI INTAN IQBAL IRA IRAWAN IRFAN IRMA
IRMAWATI IRWAN ISKANDAR ISMAIL ISNAINI ISTIQOMAH IWAN JAMAL JAMALUDIN JAYA JENI JOHAN JOKO JONI JULIA JULIANA JULIANTO JUMIATI JUNAIDI JUWITA KADEK
KARTIKA KARTINI KETUT KHAIRUL KHOIRUL KIKI KOMANG KRISNA KRISTINA KURNIA KURNIAWAN KUSUMA LAILA LARASATI LENI LESTARI LIA LIDYA LILIS LINA LINDA LISA
LUKMAN LUTFI MADE MAHARANI MAHENDRA MAHMUD MALIK MANSUR MARIA MARIANA MARLINA MARYAM MARYANI MAULANA MAYA MEGA MEGAWATI MEI MELATI MIFTAH MILA MIRA
MIRNA MOCHAMAD MOHAMAD MUHAMMAD MULYADI MULYANI MULYONO MUNIR MURNI MUSLIM MUSTAFA MUTIA NABILA NADIA NANDA NANI NASIR NASUTION NATALIA NIA NINA
NINGSIH NISA NOVA NOVI NOVIANTI NUGRAHA NUGROHO NUNUNG NUR NURAINI NURDIN NURHAYATI NURJANAH NURUL NYOMAN OKTAVIA OKTAVIANI PANGESTU PANJAITAN PERMANA
PERMATA PRABOWO PRADANA PRAMONO PRASETYA PRASETYO PRATAMA PRATIWI PRAYOGA PRIYANTO PURNAMA PURNOMO PURWANTI PURWANTO PUSPITA PUSPITASARI PUTRA PUTRI
PUTU RACHMAN RADEN RAFI RAHAYU RAHMA RAHMAN RAHMAT RAHMAWATI RAHMI RAMA RAMADHAN RAMADHANI RANGGA RANI RATIH RATNA RATNASARI RENDI RENI RETNO RIA RIAN
RIANTI RIDWAN RIFKI RIKA RIKI RINA RINI RIO RISKA RISMA RITA RIZAL RIZKI RIZKY ROBERT ROBI ROHANI ROHMAN ROMADHON RONI ROSA ROSITA RUDI RUDIANTO RUSDI
RUSLAN RUSTAM SABRINA SAFITRI SAHRUL SAIFUL SALEH SALIM SALMA SAMSUL SAMUEL SANDI SANTI SANTOSO SAPUTRA SAPUTRI SARAH SARI SARTIKA SATRIA SAVITRI
SEPTIANI SETIADI SETIAWAN SETIAWATI SETYAWAN SETYO SHINTA SIDIK SIHOMBING SILVIA SIMANJUNTAK SINAGA SINTA SIREGAR SISKA SITI SITUMORANG SLAMET SOFYAN
SOLEH SRI STEFANUS SUBAGYO SUCI SUDARMAN SUDIRMAN SUGENG SUGIANTO SUGIARTO SUHARTI SUHARTO SUHENDRA SUHERMAN SUKARDI SUKMA SULAIMAN SULASTRI SULISTIYO
SUMARNI SUMARTO SUMIATI SUNARTI SUNARTO SUPARMAN SUPRAPTO SUPRIADI SUPRIYANTO SURYA SURYADI SURYANA SURYANI SURYANTO SUSANTI SUSANTO SUSILAWATI SUSILO
SUTRISNO SUWARNO SYAHPUTRA SYAHRUL SYAIFUL SYAMSUDIN SYARIF TANTI TAUFIK TEDDY TEGUH THERESIA TIA TIKA TINA TITIN TONO TRI TRIANA TRISNA TUTI UDIN
UMAR UMI UTAMI UTOMO VERA VERONIKA VINA VIVI WAHID WAHYU WAHYUDI WAHYUNI WARDANI WAWAN WAYAN WENI WIBOWO WIDIA WIDODO WIDYA WIJAYA WIJAYANTI WINARNO
WINARTI WINDA WISNU WIWIN WULAN WULANDARI YANA YANTI YANTO YAYAN YENI YOGA YOGI YOHANES YOSEP YUDHA YUDI YULI YULIA YULIANA YULIANTI YULIANTO YUNI
YUNITA YUNUS YUSUF ZAENAL ZAHRA ZAINAL ZAINUDDIN ZAKARIA ZULFIKAR ZULKIFLI""".split()
HURUF = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,-/'():&+abcdefghijklmn"     # keluaran model baris. Huruf kecil mewakili label barisnya, n = Gol. Darah
KE = {c: i + 1 for i, c in enumerate(HURUF)}
T_BARIS, L_BARIS = 32, 640             # ukuran masukan model baris


# 1. Mencari kartu di foto ---------------------------------------------------
_panjang = lambda a, b: float(np.linalg.norm(np.subtract(a, b)))


def _kecilkan(img, w, h):
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))      # Pillow ikut merata-ratakan saat mengecilkan


def _gumpalan(m):
    """Bagian-bagian yang menyambung di topeng, terbesar dulu: [(luas, topeng)]."""
    nomor, induk, lalu = np.zeros(m.shape, np.int32), [0], []
    def akar(i):
        while induk[i] != i: i = induk[i]
        return i
    for y, b in enumerate(m):
        d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
        kini = []
        for a, z in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            sama = {akar(n) for p, q, n in lalu if p <= z and q >= a}
            n = min(sama) if sama else len(induk)
            if not sama: induk.append(n)
            for s in sama: induk[s] = n
            nomor[y, a:z] = n
            kini.append((a, z, n))
        lalu = kini
    nomor = np.array([akar(i) for i in range(len(induk))])[nomor]
    luas = np.bincount(nomor.ravel())
    luas[0] = 0
    return [(int(luas[i]), nomor == i) for i in np.argsort(-luas) if luas[i]]


def _tepi(p, m):
    """Titik tepat di garis p = 0,5 pada tepi gumpalan m, lebih halus daripada ukuran piksel."""
    p, m, titik = np.pad(p, 1), np.pad(m, 1), []
    for sumbu in (0, 1):
        a, b = (p[:-1], p[1:]) if sumbu == 0 else (p[:, :-1], p[:, 1:])
        ma, mb = (m[:-1], m[1:]) if sumbu == 0 else (m[:, :-1], m[:, 1:])
        y, x = np.nonzero((ma != mb) & ((a > .5) != (b > .5)))
        t = (.5 - a[y, x]) / (b[y, x] - a[y, x])
        titik.append(np.stack([x + t * (sumbu == 1), y + t * (sumbu == 0)], 1))
    return np.concatenate(titik) - .5                         # -1 karena bantalan, +0,5 supaya tengah piksel


def _kulit(p):
    """Selubung cembung, searah jarum."""
    p = np.unique(p, axis=0)
    def separuh(q):
        k = []
        for t in q:
            while len(k) > 1 and (k[-1][0] - k[-2][0]) * (t[1] - k[-2][1]) - (k[-1][1] - k[-2][1]) * (t[0] - k[-2][0]) <= 0: k.pop()
            k.append(t)
        return k[:-1]
    return np.array(separuh(p.tolist()) + separuh(p[::-1].tolist()))


def _urut(q):
    """Searah jarum jam. Tetap benar di sudut 45 derajat, tidak seperti cara jumlah dan selisih x-y."""
    c = q - q.mean(0)
    return q[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]


def _segi_empat(tepi):
    """Kotak terkecil yang memuat tepi, lalu tiap sisinya dicocokkan ke garis. Sudut kartu yang membulat tidak ikut terpotong."""
    k = _kulit(tepi)
    e = np.roll(k, -1, 0) - k
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    a, b = k @ e.T, k @ np.stack([-e[:, 1], e[:, 0]])
    i = np.argmin(np.ptp(a, 0) * np.ptp(b, 0))
    u, v = e[i], np.array([-e[i][1], e[i][0]])
    a0, a1, b0, b1 = a[:, i].min(), a[:, i].max(), b[:, i].min(), b[:, i].max()
    kotak = np.array([u * x + v * y for x, y in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
    garis = []
    for i in range(4):
        p, q = kotak[i], kotak[(i + 1) % 4]
        n = _panjang(p, q)
        arah = (q - p) / n
        s, j = (tepi - p) @ arah / n, (tepi - p) @ np.array([-arah[1], arah[0]])
        pilih = (s > .15) & (s < .85) & (np.abs(j) < .2 * _panjang(q, kotak[(i + 2) % 4]))
        if pilih.sum() < 8: return _urut(kotak)
        s, j, w = s[pilih], j[pilih], np.ones(pilih.sum())
        for _ in range(12):                                   # garis dengan titik menyimpang diberi bobot kecil
            m, c = np.polyfit(s, j, 1, w=np.sqrt(w))
            sisa = np.abs(j - m * s - c)
            w = 1 / np.maximum(1, sisa / (1.5 * np.median(sisa) + 1e-6))
        t = np.array([-arah[1], arah[0]])
        garis.append(np.cross([*(p + t * c), 1], [*(q + t * (m + c)), 1]))
    q = []
    for i in range(4):
        t = np.cross(garis[i - 1], garis[i])
        if abs(t[2]) < 1e-9: return _urut(kotak)
        q.append(t[:2] / t[2])
    q = np.array(q)
    luas = lambda z: abs(np.sum(z[:, 0] * np.roll(z[:, 1], -1) - z[:, 1] * np.roll(z[:, 0], -1))) / 2
    return _urut(q if .85 < luas(q) / max(1, luas(k)) < 1.25 else kotak)


def _peta(img):
    x = _kecilkan(img, 384, 384).astype(np.float32) / 255
    y = yield "kartu", ((x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])).transpose(2, 0, 1)[None]
    return 1 / (1 + np.exp(-y[0, 0]))


def _cari(img):
    """Empat sudut kartu terbesar dan jumlah kartu. Sudut None kalau tidak ada kartu."""
    t, l = img.shape[:2]
    p = yield from _peta(img)
    g = [x for x in _gumpalan(p > .5) if x[0] > .004 * p.size]
    if not g: return None, 0
    jumlah = sum(luas > .3 * g[0][0] for luas, _ in g)
    tepi = _tepi(p, g[0][1]) * [l / 384, t / 384]
    (x0, y0), (x1, y1) = tepi.min(0), tepi.max(0)
    if (x1 - x0) * (y1 - y0) < .5 * t * l:                    # kartu kecil di foto: potong dulu, lalu cari lagi supaya tepinya lebih pas
        m = .25 * max(x1 - x0, y1 - y0)
        a, b = int(max(0, x0 - m)), int(max(0, y0 - m))
        potong = img[b:int(y1 + m), a:int(x1 + m)]
        p = yield from _peta(potong)
        u = _gumpalan(p > .5)
        if u and u[0][0] / p.size * potong.shape[0] * potong.shape[1] > .5 * g[0][0] / p.size * t * l:
            tepi = _tepi(p, u[0][1]) * [potong.shape[1] / 384, potong.shape[0] / 384] + [a, b]
    return _segi_empat(tepi), jumlah


# 2. Meluruskan --------------------------------------------------------------
def _perspektif(dari, ke):
    a = []
    for (x, y), (u, v) in zip(dari, ke): a += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    return np.append(np.linalg.solve(np.array(a, float), np.array(ke, float).ravel()), 1).reshape(3, 3)


def _ambil(img, x, y):
    """Nilai gambar di titik pecahan, interpolasi bikubik. Di luar gambar memakai piksel tepinya."""
    t, l = img.shape[:2]
    x0, y0 = np.floor(x), np.floor(y)
    def bobot(s):                                             # A = -0,75
        s, r = s.astype(np.float32), (1 - s).astype(np.float32)
        p = lambda d: ((-.75 * d + 3.75) * d - 6) * d + 3
        q = lambda d: (1.25 * d - 2.25) * d * d + 1
        return p(s + 1), q(s), q(r), p(r + 1)
    wx, wy = bobot(x - x0), bobot(y - y0)
    x0, y0 = (np.clip(v, -9, 99999).astype(np.int32) for v in (x0, y0))
    datar = img.reshape(t * l, -1).astype(np.float32)
    hasil = np.zeros((x.size, datar.shape[1]), np.float32)
    for j in range(4):
        b = np.clip(y0 + j - 1, 0, t - 1) * l
        for i in range(4): hasil += datar[b + np.clip(x0 + i - 1, 0, l - 1)] * (wx[i] * wy[j])[:, None]
    return hasil


def _luruskan(img, sudut):
    """Kartu di kanvas W x H."""
    s = min(1, W / max(_panjang(sudut[0], sudut[1]), _panjang(sudut[3], sudut[2]), 1))
    if s < .95:                                               # kartu lebih besar daripada kanvas: kecilkan dulu supaya hurufnya tidak bergerigi
        img = np.asarray(Image.fromarray(img).resize((round(img.shape[1] * s), round(img.shape[0] * s)), Image.LANCZOS))
        sudut = sudut * s
    m = _perspektif([(0, 0), (W, 0), (W, H), (0, H)], sudut)
    y, x = (v.ravel().astype(np.float64) for v in np.mgrid[0:H, 0:W])
    a, b, c = (r[0] * x + r[1] * y + r[2] for r in m)
    return np.clip(np.rint(_ambil(img, a / c, b / c)), 0, 255).astype(np.uint8).reshape(H, W, 3)


_abu = lambda k: np.asarray(Image.fromarray(k).convert("L"))
def _norma(x):
    x = x.astype(np.float32)
    return (x - x.mean()) / (x.std() + 8)


# 3. Letak baris -------------------------------------------------------------
def _letak(g):
    """Arah kartu (berapa kali 90 derajat), lalu untuk 14 baris: titik awal label, titik dua, dan titik di 0,6 lebar kartu, serta tingginya puncak."""
    x = _norma(np.asarray(Image.fromarray(g).resize((320, 208), Image.BOX)))[None, None]
    y, k = yield "letak", x
    e = np.exp(k[0, :4] - k[0, :4].max())
    p = y[0].reshape(42, -1)
    p = np.exp(p - p.max(1, keepdims=True))
    p = (p / p.sum(1, keepdims=True)).reshape(42, 52, 80)
    titik, yakin = np.zeros((42, 2)), np.zeros(42)
    for i, q in enumerate(p):
        b, a = np.unravel_index(q.argmax(), q.shape)
        ys, xs = slice(max(0, b - 2), b + 3), slice(max(0, a - 2), a + 3)
        z = q[ys, xs]
        yakin[i] = z.sum()
        titik[i] = (z.sum(0) @ (np.arange(80)[xs] + .5) / z.sum() * W / 80, z.sum(1) @ (np.arange(52)[ys] + .5) / z.sum() * H / 52)
    return e / e.sum(), titik.reshape(14, 3, 2), yakin.reshape(14, 3), float(1 / (1 + np.exp(-k[0, 4])))


def _potong(g, a, c, e, geser=0.0):
    """Potongan satu baris untuk model baris, dan fungsi dari kolomnya kembali ke kanvas."""
    d = (e - a) / _panjang(a, e)
    u = np.array([-d[1], d[0]])
    o = a - d * (.012 * W / d[0]) + u * geser
    s, t = .655 * W / L_BARIS, .0525 * H / T_BARIS
    ys, xs = np.mgrid[0:T_BARIS, 0:L_BARIS]
    x, y = (o[i] + xs * s * d[i] + (ys - T_BARIS / 2) * t * u[i] for i in (0, 1))
    x, y = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
    i, j = x.astype(int), y.astype(int)
    p, q = x - i, y - j
    f = g.astype(np.float32)
    v = (f[j, i] * (1 - p) + f[j, i + 1] * p) * (1 - q) + (f[j + 1, i] * (1 - p) + f[j + 1, i + 1] * p) * q
    return _norma(v), lambda k: o + d * (k * s)


# 4. Dari keluaran CTC ke teks -----------------------------------------------
def _peluang(lp, daftar):
    """Log peluang tiap teks di `daftar` menurut CTC. lp: langkah x huruf, log."""
    n = max(map(len, daftar))
    huruf = np.zeros((len(daftar), 2 * n + 1), int)
    for i, t in enumerate(daftar): huruf[i, 1:2 * len(t):2] = [KE[c] for c in t]
    loncat = np.zeros(huruf.shape, bool)                      # boleh melompati jeda kalau huruf sebelumnya berbeda
    loncat[:, 3::2] = huruf[:, 3::2] != huruf[:, 1:-2:2]
    a = np.full(huruf.shape, -np.inf)
    a[:, :2] = lp[0, huruf[:, :2]]
    for x in lp[1:]:
        b = np.logaddexp(a[:, 1:], a[:, :-1])
        b[:, 1:] = np.where(loncat[:, 2:], np.logaddexp(b[:, 1:], a[:, :-2]), b[:, 1:])
        a = np.concatenate([a[:, :1], b], 1) + x[huruf]
    u = np.array([2 * len(t) for t in daftar])
    i = np.arange(len(daftar))
    return np.logaddexp(a[i, u], np.where(u > 0, a[i, u - 1], -np.inf))


def _calon(lp, awal, boleh, lebar=24):
    """Pencarian berkas: teks paling mungkin yang diawali `awal` dan hanya memakai huruf `boleh`. [(teks, log peluang)], terbaik dulu."""
    pakai = [KE[c] for c in dict.fromkeys(awal + boleh)]
    berkas = {"": (0.0, -np.inf)}                             # teks: (berakhir jeda, berakhir huruf)
    for x in lp:
        if x[0] > -1e-4:                                      # langkah yang pasti jeda
            berkas = {t: (np.logaddexp(b, h) + x[0], -np.inf) for t, (b, h) in berkas.items()}
            continue
        baru = defaultdict(lambda: [-np.inf, -np.inf])
        kuat = [k for k in pakai if x[k] > -9]
        for t, (b, h) in berkas.items():
            s = np.logaddexp(b, h)
            q = baru[t]
            q[0] = np.logaddexp(q[0], s + x[0])
            if t: q[1] = np.logaddexp(q[1], h + x[KE[t[-1]]])
            for k in kuat:
                c = HURUF[k - 1]
                if len(t) < len(awal) and c != awal[len(t)] or len(t) >= len(awal) and c not in boleh: continue
                r = baru[t + c]
                r[1] = np.logaddexp(r[1], (b if t and t[-1] == c else s) + x[k])
        berkas = dict(sorted(baru.items(), key=lambda t: -np.logaddexp(*t[1]))[:lebar])
    return [(t[len(awal):], float(np.logaddexp(*v))) for t, v in berkas.items() if len(t) >= len(awal)]


ANGKA, ABJAD = "0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BEBAS = " " + ABJAD + ANGKA + ".,-/'():&+"
_rapat = lambda t: re.sub(r"[^A-Z0-9]", "", t)
_mirip = lambda a, b: SequenceMatcher(None, a, b).ratio()


def _tanggal(t):
    try: h, b, th = map(int, t.split("-")); return date(th, b, h) if 1900 <= th <= 2100 else None
    except ValueError: return None


def _sah(k, t):
    """Apakah bentuk teksnya masuk akal untuk isian ini."""
    if k == "nik": return len(t) == 16
    if k == "rt_rw": return bool(re.fullmatch(r"\d{3}/\d{3}", t))
    if k == "tempat_tgl_lahir": return bool(re.fullmatch(r"\S.*, \d{2}-\d{2}-\d{4}", t)) and _tanggal(t[-10:]) is not None
    if k == "berlaku_hingga": return t == "SEUMUR HIDUP" or _tanggal(t.replace(" ", "")) is not None
    return bool(t.strip())


HURUF_ISI = {"nik": ANGKA, "rt_rw": ANGKA + "/", "berlaku_hingga": ANGKA + "- SEUMRHIDP", "nama": " " + ABJAD + ".,'-", "tempat_tgl_lahir": " " + ABJAD + ANGKA + ".,-'()/"}


_nyata = lambda p: float(min(1, np.exp((p + 7) / 3)))         # peluang teksnya terlalu kecil: tidak ada pilihan yang cocok dengan fotonya


def _baca_isi(k, lp):
    """(teks, yakin 0..1) untuk satu isian. Yakin adalah bagian peluang yang jatuh ke teks terpilih."""
    awal = chr(ord("a") + BARIS.index(k))
    if k in PILIHAN or k == "pekerjaan":
        daftar = PILIHAN.get(k, PEKERJAAN)
        p = _peluang(lp, [awal + t for t in daftar])
        if k == "kewarganegaraan": p[1] -= 3                  # WNA jarang, jadi butuh bukti lebih kuat
        i = int(p.argmax())
        yakin = float(np.exp(p[i] - np.logaddexp.reduce(p)))
        if p[i] < -25: return "", 0.0                         # tidak ada tulisannya, jangan menebak dari daftar
        if k in PILIHAN: return daftar[i], yakin * _nyata(p[i])
        bebas = max((v for _, v in _calon(lp, awal, BEBAS, 12)), default=-np.inf)
        if p[i] > bebas - 5: return daftar[i], yakin * _nyata(p[i]) * float(min(1, np.exp((p[i] - bebas) / 4)))
    c = _calon(lp, awal, HURUF_ISI.get(k, BEBAS), 60 if k in ("nik", "tempat_tgl_lahir", "berlaku_hingga") else 24)
    c = [(re.sub(r" +", " ", t).strip(), p) for t, p in c]
    if not c: return "", 0.0
    if k in ("nama", "tempat_tgl_lahir"): c = _lazim(k, lp, awal, c)
    semua = np.logaddexp.reduce([p for _, p in c])
    gabung = defaultdict(lambda: -np.inf)
    for t, p in c: gabung[t] = np.logaddexp(gabung[t], p)
    sah = {t: p for t, p in gabung.items() if _sah(k, t)} or gabung
    t = max(sah, key=sah.get)
    return t.replace(" ", "") if k == "berlaku_hingga" and t[:1].isdigit() else t, float(np.exp(sah[t] - max(semua, np.log(.5))) if sah[t] > -30 else 0)


def _lazim(k, lp, awal, c):
    """Tambahkan calon dengan kata yang lazim (nama orang, nama kota), dan beri kata itu sedikit keuntungan."""
    pisah = lambda t: t.rsplit(", ", 1) if k == "tempat_tgl_lahir" and ", " in t else [t]
    lazim, untung = (NAMA, 3.5) if k == "nama" else (KOTA, 2.5)
    himpunan = set(lazim)
    baru = {t for t, _ in c}
    for t, _ in c[:8]:
        kata = t.split(" ") if k == "nama" else pisah(t)[:1]
        ekor = "" if k == "nama" else ", " + pisah(t)[1] if len(pisah(t)) > 1 else ""
        ganti = []
        for w in kata:
            dekat = sorted(((_mirip(w, z), z) for z in lazim if abs(len(z) - len(w)) < 3), reverse=True)[:12] if len(w) > 2 and w not in himpunan else []
            ganti.append([w] + [z for m, z in dekat if m > .5])
        utama = [w[0] for w in ganti]
        for i, d in enumerate(ganti): baru |= {" ".join(utama[:i] + [z] + utama[i + 1:]) + ekor for z in d}
        if len(ganti) == 2: baru |= {f"{a} {b}{ekor}" for a in ganti[0] for b in ganti[1]}
    baru = [t for t in baru if t]
    if not baru: return c
    p = _peluang(lp, [awal + t for t in baru])
    nilai = [q + untung * sum(w in himpunan for w in (t.split(" ") if k == "nama" else pisah(t)[:1])) for t, q in zip(baru, p)]
    atas = max(nilai)
    dasar = np.logaddexp.reduce(p) - np.logaddexp.reduce(nilai)              # supaya jumlah peluangnya tetap, keuntungannya hanya mengubah urutan
    return sorted(((t, float(v + dasar)) for t, v in zip(baru, nilai) if v > atas - 12), key=lambda t: -t[1])


# 5. Wilayah -----------------------------------------------------------------
def _daftar_wilayah():
    """{kode: nama} kecamatan dan {kode kecamatan: [nama]} kelurahan, Kepmendagri 300.2.2-2430 Tahun 2025, github.com/cahyadsn/wilayah (MIT)."""
    kec, kel, kota = {}, defaultdict(list), {"JAKARTA"}
    with gzip.open(SINI / "wilayah.csv.gz", "rt", encoding="utf-8") as f:
        for b in f:
            kode, nama = b.rstrip("\n").split(";")
            if len(kode) == 4: kota.add(re.sub(r"^(KABUPATEN|KOTA)( ADMINISTRASI| ADM\.?)? ", "", nama.upper()))
            if len(kode) == 6: kec[kode] = nama
            elif len(kode) > 6: kel[kode[:6]].append(nama)
    return kec, kel, sorted(kota)


KECAMATAN, KELURAHAN, KOTA = _daftar_wilayah()


def _wilayah(kec, kel, nik, lp_kec, lp_kel):
    """Pasangan kecamatan dan kelurahan resmi yang paling cocok dengan hurufnya. Awalan NIK dipakai sebagai petunjuk, bukan syarat."""
    a, b = _rapat(kec), _rapat(kel)
    dekat = lambda kode: 1.5 * (nik[:4] == kode[:4]) + 1 * (nik[:6] == kode)
    mirip = sorted(((_mirip(a, _rapat(n)) + .1 * dekat(k), k) for k, n in KECAMATAN.items()), reverse=True)[:120]
    kode = [k for _, k in mirip]
    ada = set(kode)
    if len(b) > 3:                                            # kelurahannya mungkin lebih jelas daripada kecamatannya
        kode += [k for k, d in KELURAHAN.items() if k not in ada and any(_rapat(n) == b for n in d)][:80]
    pk = dict(zip(kode, _peluang(lp_kec, ["h" + _bersih(KECAMATAN[k]) for k in kode])))
    pasangan = [(k, n) for k in sorted(kode, key=lambda k: -pk[k] - dekat(k))[:60] for n in KELURAHAN[k]]
    pasangan = sorted(pasangan, key=lambda q: -_mirip(b, _rapat(q[1])) + .02 * pk[q[0]] * -1)[:300]
    if not pasangan: return None
    p = _peluang(lp_kel, ["g" + _bersih(n) for _, n in pasangan])
    skor = [pk[k] + q + dekat(k) for (k, _), q in zip(pasangan, p)]
    i = int(np.argmax(skor))
    k, n = pasangan[i]
    return KECAMATAN[k], n, float(pk[k]), float(p[i])


_bersih = lambda t: "".join(c for c in t.upper() if c in BEBAS)


# 6. Semua langkah -----------------------------------------------------------
def baca(img, putar=None):
    """img RGB. `putar` (0/90/180/270) memaksa arah kartu, None berarti dicari sendiri. Generator, lihat keterangan di atas."""
    sudut, jumlah = yield from _cari(img)
    ada = sudut is not None
    if not ada:
        t, l = img.shape[:2]
        sudut = np.array([[0, 0], [l, 0], [l, t], [0, t]], float)
    if _panjang(sudut[0], sudut[1]) < _panjang(sudut[1], sudut[2]): sudut = np.roll(sudut, -1, 0)      # sisi panjang selalu jadi sisi atas atau bawah
    putaran = 0 if putar is None else putar // 90
    kartu = _luruskan(img, np.roll(sudut, -putaran, 0))
    g = _abu(kartu)
    arah, titik, yakin, dua = yield from _letak(g)
    if putar is None and arah.argmax():                       # belum tegak: putar, lalu cari lagi letak barisnya
        putaran = int(arah.argmax())
        kartu = _luruskan(img, np.roll(sudut, -putaran, 0))
        g = _abu(kartu)
        _, titik, yakin, dua = yield from _letak(g)
    s = np.roll(sudut, -putaran, 0)
    n = 14 if dua > .5 else 13
    strip = [_potong(g, *titik[i]) for i in range(n)]
    lain = [_potong(g, *titik[i], geser)[0] for geser in GESER for i in range(n)]                       # baca lagi dengan geseran kecil, lalu dirata-rata
    y = yield "baris", np.stack([x for x, _ in strip] + lain)[:, None]                                  # baris x langkah x huruf
    lp = (y - np.logaddexp.reduce(y, -1, keepdims=True)).astype(float).reshape(1 + len(GESER), n, *y.shape[1:]).mean(0)
    lp -= np.logaddexp.reduce(lp, -1, keepdims=True)
    isi, label = {}, 0
    n = KE["n"]
    t = int((lp[3][:, n] > min(lp[3][:, n].max(), np.log(.1)) - 1e-9).argmax())                         # tempat label Gol. Darah, di kanan jenis kelamin
    for i, k in enumerate(BARIS):
        teks, p = _baca_isi(k, lp[i][:t] if k == "jenis_kelamin" and lp[3][:, n].max() > np.log(.3) else lp[i])
        label += bool(np.exp(lp[i][:60, KE[chr(97 + i)]]).max() > .5)                                   # model membaca label yang memang seharusnya di baris itu
        isi[k] = dict(nilai=teks, yakin=p, kotak=_kotak(lp[i], strip[i][1], titik[i]))
    if dua > .5:
        c = _calon(lp[13], "", BEBAS)
        if c and c[0][0].strip(): isi["alamat"].update(nilai=(isi["alamat"]["nilai"] + " " + c[0][0].strip()).strip(), yakin=min(isi["alamat"]["yakin"], float(np.exp(c[0][1]))))
    x = lp[3][max(0, t - 1):].copy()                          # golongan darah ada di baris yang sama, di kanan jenis kelamin
    p = _peluang(x, ["n" + v for v in PILIHAN["gol_darah"]] + ["n"])
    p[0] = np.logaddexp(p[0], p[-1])                          # tanpa huruf sama artinya dengan tanda -
    mutlak = p.max()
    p = np.exp(p[:-1] - np.logaddexp.reduce(p[:-1]))
    isi["gol_darah"] = dict(nilai=PILIHAN["gol_darah"][int(p.argmax())] if mutlak > -25 else "", yakin=float(p.max()) * _nyata(mutlak), kotak=_kotak(lp[3], strip[3][1], titik[3], t))
    w = _wilayah(isi["kecamatan"]["nilai"], isi["kel_desa"]["nilai"], isi["nik"]["nilai"], lp[7], lp[6])
    if w:                                                     # pasangan resmi dipakai kalau hampir sama cocoknya dengan bacaan bebas
        bebas = [max(float(_peluang(lp[i], [c + isi[k]["nilai"]])[0]), -30) for i, c, k in ((7, "h", "kecamatan"), (6, "g", "kel_desa"))]
        turun = [max(0, b - q) for b, q in zip(bebas, w[2:])]
        if sum(turun) < 9 and min(w[2:]) > -16:
            for k, v, b in zip(("kecamatan", "kel_desa"), w, turun):
                isi[k].update(nilai=v, yakin=max(isi[k]["yakin"] if v == isi[k]["nilai"] else 0, float(np.exp(-sum(turun) / 5) * _nyata(min(w[2:]) + 2))))
    tajam, silau = _mutu(g)
    atas = s[1] + s[2] - s[0] - s[3]                          # arah kiri ke kanan kartu di foto asli
    lebar = int(min(_panjang(s[0], s[1]), _panjang(s[3], s[2])))
    return dict(kartu=kartu, sudut=s, ketemu=ada, jumlah=jumlah, arah=putaran * 90, lebar=lebar,
                miring=float(np.degrees(np.arctan2(atas[1], atas[0]))), label=label, tajam=tajam, silau=silau, isi=_periksa(isi, lebar < LEBAR_MIN))


def _kotak(lp, ke_kanvas, titik, mulai=None):
    """Letak isian di kanvas, untuk disorot di layar. Mulai dari titik dua, sampai huruf terakhir."""
    k = lp.argmax(1)
    huruf = np.flatnonzero((k > 0) & (k <= KE["+"]))
    n = np.flatnonzero(k == KE["n"])
    huruf = huruf[huruf > mulai] if mulai is not None else huruf[huruf < n[0]] if len(n) else huruf
    if not len(huruf): return None
    a, b = ke_kanvas(huruf[0] * 4 - 6) if mulai is not None else titik[1] + [8, 0], ke_kanvas(huruf[-1] * 4 + 20)
    if b[0] < a[0] + 12: b = b + [a[0] + 12 - b[0], 0]
    return [float(a[0]), float(min(a[1], b[1]) - 17), float(b[0]), float(max(a[1], b[1]) + 17)]


def _periksa(isi, kecil=False):
    """Beri alasan pada isian yang meragukan. NIK memuat tanggal lahir, tanggal ditambah 40 untuk perempuan."""
    for k in URUTAN:
        v = isi[k]
        if not v["nilai"]: v["cek"] = "Not readable"
        elif not _sah(k, v["nilai"]): v["cek"] = f"Read {len(v['nilai'])} digits, should be 16" if k == "nik" else "Unexpected format"
        else: v["cek"] = "" if v["yakin"] >= (YAKIN_MIN_KECIL if kecil else YAKIN_MIN) else "The text is unclear, compare with the card"
    nik, t, jk = isi["nik"], _tanggal(isi["tempat_tgl_lahir"]["nilai"][-10:]), isi["jenis_kelamin"]["nilai"]
    if len(nik["nilai"]) == 16 and t and jk:
        cocok = nik["nilai"][6:12] == f"{t.day + 40 * (jk == 'PEREMPUAN'):02d}{t:%m%y}"
        nik["cocok"] = cocok and not nik["cek"]
        if not cocok: nik["cek"] = "Does not match the birth date or sex"
    return isi


YAKIN_MIN, YAKIN_MIN_KECIL = .6, .9
GESER = (-2.5, 2.5, -4, 4)


def _mutu(g):
    """Ketajaman (varians Laplacian dibagi kontras) dan bagian yang silau, di area tulisan. Idenya dari docuSnap (MIT) dan iApp eKYC SDK (Apache-2.0)."""
    a = np.asarray(Image.fromarray(g).resize((856, 540), Image.BOX))[60:470, 30:560].astype(float)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    return float(lap.var() / max(1, a.std() ** 2) * 100), float((a > 248).mean())


def buka(data, piksel=None):
    """Foto dari berkas: (RGB paling besar 2400 piksel, ukuran aslinya).

    `piksel` (tinggi x lebar x 3) hasil buka milik browser: JPEG-nya dibuka sama persis dengan Pillow di laptop, tidak seperti Pillow di Pyodide.
    Tidak dipakai kalau browsernya mengubah gambar, misalnya demi privasi."""
    try:
        img = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"])
        if img.width * img.height > 60_000_000: raise OverflowError
        img = ImageOps.exif_transpose(img).convert("RGB")     # ikuti arah kamera ponsel
    except OverflowError: raise ValueError("The image is larger than 60 megapixels. Make it smaller, then try again.")
    except (OSError, ValueError, SyntaxError): raise ValueError("This file is not an image that can be opened. Use JPG, PNG, or WEBP.")
    if piksel is not None and piksel.shape[:2] == img.size[::-1] and np.abs(np.asarray(img)[::7, ::7].astype(int) - piksel[::7, ::7]).mean() < 2: img = Image.fromarray(piksel)
    asli = img.size
    img.thumbnail((2400, 2400))
    return np.array(img), asli


def untuk_layar(h, img, asli):
    """Hasil baca() dalam bentuk yang dipakai web/app.js."""
    skala = asli[0] / img.shape[1]
    f = io.BytesIO()
    Image.fromarray(h["kartu"]).save(f, "JPEG", quality=90)
    return dict(
        kartu="data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode(), ukuran_kartu=[W, H], ukuran_foto=asli,
        sudut=(h["sudut"] * skala).round(1).tolist(), ketemu=h["ketemu"], jumlah=int(h["jumlah"]), arah=h["arah"],
        miring=round(h["miring"]), lebar=round(h["lebar"] * skala), lebar_min=LEBAR_MIN, buram=bool(h["tajam"] < TAJAM_MIN), silau=bool(h["silau"] > .05), terbaca=h["label"],
        isi=[dict(kunci=k, label=LABEL[k], nilai=v["nilai"], cek=v["cek"], cocok=v.get("cocok"), pilihan=PILIHAN.get(k), kotak=v["kotak"])
             for k in URUTAN for v in [h["isi"][k]]])


class Pembaca:
    """Versi laptop: model dijalankan ONNX Runtime."""
    def __init__(self):
        import onnxruntime
        self.sesi = {m: onnxruntime.InferenceSession(str(SINI / "web" / "model" / f"{m}.onnx")) for m in ("kartu", "letak", "baris")}

    def baca(self, img, putar=None):
        langkah, balas = baca(img, putar), None
        try:
            while True:
                model, x = langkah.send(balas)
                y = self.sesi[model].run(None, {"x": x.astype(np.float32)})
                balas = y if len(y) > 1 else y[0]
        except StopIteration as e: return e.value
