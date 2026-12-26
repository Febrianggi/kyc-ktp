"""python -m unittest: kartu contoh harus terbaca di sudut mana pun."""
import unittest

import contoh
import ktp


class Baca(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.p = ktp.Pembaca()

    def test_putaran(self):
        benar = {k: dict(contoh.ISI)[l] for k, l, _ in ktp.BARIS}
        for sudut in (0, 45, 90, 180, 270):
            with self.subTest(sudut=sudut):
                h = self.p.baca(contoh.foto(sudut, miring=.02, benih=sudut))
                salah = {k: h["isi"].get(k, {}).get("nilai") for k, v in benar.items() if h["isi"].get(k, {}).get("nilai", "").replace(" ", "") != v.replace(" ", "")}
                self.assertLessEqual(len(salah), 1, salah)
                self.assertTrue(h["isi"]["nik"]["cocok"])

    def test_gol_darah_dan_garis_miring(self):
        for gol, alamat in (("-", "JL. CONTOH NO. 12/5"), ("B", "BLOK B/8 NO. 3"), ("AB", "JL. CONTOH GG. 7/I")):
            with self.subTest(gol=gol, alamat=alamat):
                isi = self.p.baca(contoh.foto(5, miring=.02, benih=1, gol=gol, Alamat=alamat))["isi"]
                self.assertEqual(isi["gol_darah"]["nilai"], gol)
                rapat = lambda t: t.replace(" ", "").replace(".", "")      # titik yang hilang tidak mengubah arti
                self.assertEqual(rapat(isi["alamat"]["nilai"]), rapat(alamat))

    def test_wilayah(self):
        isi = {k: dict(nilai=v, yakin=1) for k, v in dict(provinsi="JAWA BARAT", kab_kota="KOTA BANDUNG", kecamatan="COBL0NG", kel_desa="XYZ").items()}
        ktp._wilayah(isi)
        self.assertEqual(isi["kecamatan"]["nilai"], "COBLONG")
        self.assertIn("Dibetulkan", isi["kecamatan"]["cek"])
        self.assertEqual(isi["kel_desa"]["nilai"], "XYZ")          # tidak ditebak, hanya ditandai
        self.assertTrue(isi["kel_desa"]["cek"])

    def test_tidak_ada_salah_diam(self):
        r = ktp._rapikan
        for k, v in (("status_perkawinan", "CERAI"), ("status_perkawinan", "UM KAWIN"), ("kewarganegaraan", "INA"), ("rt_rw", "0083/004"),
                     ("rt_rw", "1003/004"), ("alamat", "JL. X NO. 1/LL"), ("alamat", "BLOK BL8"), ("gol_darah", "8")):
            self.assertTrue(r(k, v)[1], (k, v))
        self.assertEqual(r("pekerjaan", "BURUH TANIIPERKEBUNAN"), ("BURUH TANI/PERKEBUNAN", ""))
        self.assertEqual(r("pekerjaan", "KARYAWAN BUMD"), ("KARYAWAN BUMD", ""))
        self.assertEqual(r("alamat", "GG. 5L NO. 10"), ("GG. 5L NO. 10", ""))
        self.assertTrue(all(v["cek"] for v in ktp._periksa({}).values()))      # yang tidak terbaca pun ditandai

    def test_nik_perempuan(self):
        isi = {k: dict(nilai=v, yakin=1) for k, v in
               dict(nik="0000004101900001", tempat_tgl_lahir="X, 01-01-1990", jenis_kelamin="PEREMPUAN").items()}
        self.assertTrue(ktp._periksa(isi)["nik"]["cocok"])


if __name__ == "__main__":
    unittest.main()
