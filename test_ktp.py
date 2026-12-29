"""python -m unittest: kartu contoh harus terbaca di sudut mana pun, juga saat kecil di foto."""
import unittest

import numpy as np

import contoh
import ktp

RAPAT = lambda t: t.replace(" ", "").replace(".", "")          # titik yang hilang tidak mengubah arti
BENAR = {k: v for k, (_, v) in zip(ktp.BARIS, contoh.ISI)}


class Baca(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.p = ktp.Pembaca()

    def cocok(self, h, benar):
        self.assertEqual({k: RAPAT(h["isi"][k]["nilai"]) for k in benar}, {k: RAPAT(v) for k, v in benar.items()})

    def test_putaran(self):
        for sudut in (0, 45, 90, 180, 270):
            with self.subTest(sudut=sudut):
                h = self.p.baca(contoh.foto(sudut, miring=.02, benih=sudut))
                self.cocok(h, BENAR)
                self.assertTrue(h["isi"]["nik"]["cocok"])

    def test_kartu_kecil(self):
        for lebar in (450, 350, 250):
            with self.subTest(lebar=lebar): self.cocok(self.p.baca(contoh.foto(5, lebar, miring=.01, benih=1)), BENAR)

    def test_gol_darah_dan_garis_miring(self):
        for gol, alamat in (("-", "JL. CONTOH NO. 12/5"), ("B", "BLOK B/8 NO. 3"), ("AB", "JL. CONTOH GG. 7/I")):
            with self.subTest(gol=gol, alamat=alamat):
                self.cocok(self.p.baca(contoh.foto(5, miring=.02, benih=1, gol=gol, Alamat=alamat)), {"gol_darah": gol, "alamat": alamat})

    def test_dipaksa_terbalik_lalu_dibalik_lagi(self):
        foto = contoh.foto(0)
        self.assertEqual(self.p.baca(foto)["arah"], 0)
        self.assertEqual(self.p.baca(foto, 180)["arah"], 180)

    def test_tanpa_kartu(self):
        h = self.p.baca(np.full((400, 600, 3), 90, np.uint8))
        self.assertLess(h["label"], 3)
        self.assertTrue(all(v["cek"] for v in h["isi"].values()), h["isi"])


class Isian(unittest.TestCase):
    def test_bentuk(self):
        for k, v, sah in (("nik", "1" * 16, True), ("nik", "1" * 15, False), ("rt_rw", "003/004", True), ("rt_rw", "0083/004", False),
                          ("tempat_tgl_lahir", "BANDUNG, 01-01-1990", True), ("tempat_tgl_lahir", "BANDUNG, 31-02-1990", False), ("berlaku_hingga", "SEUMUR HIDUP", True)):
            self.assertEqual(ktp._sah(k, v), sah, (k, v))

    def test_nik_perempuan(self):
        isi = {k: dict(nilai="X", yakin=1) for k in ktp.URUTAN}
        for k, v in dict(nik="0000004101900001", tempat_tgl_lahir="X, 01-01-1990", jenis_kelamin="PEREMPUAN").items(): isi[k]["nilai"] = v
        self.assertTrue(ktp._periksa(isi)["nik"]["cocok"])

    def test_peluang(self):
        """Jumlah peluang semua teks pendek harus 1, dan pencarian berkas menemukan yang terbesar."""
        r = np.random.default_rng(0)
        y = np.full((4, len(ktp.HURUF) + 1), -40.0)
        pakai = [0, ktp.KE["A"], ktp.KE["B"]]
        y[:, pakai] = r.normal(size=(4, 3))
        lp = y - np.logaddexp.reduce(y, 1, keepdims=True)
        teks = [t for t in map("".join, __import__("itertools").chain.from_iterable(__import__("itertools").product("AB", repeat=n) for n in range(1, 5)))]
        p = ktp._peluang(lp, teks)
        self.assertAlmostEqual(np.exp(p).sum() + np.exp(lp[:, 0].sum()), 1, 6)
        c = [x for x in ktp._calon(lp, "", "AB") if x[0]]
        self.assertEqual(c[0][0], teks[int(p.argmax())])
        self.assertAlmostEqual(c[0][1], p.max(), 6)


if __name__ == "__main__":
    unittest.main()
