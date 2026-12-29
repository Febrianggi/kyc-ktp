const $ = id => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const AJAKAN = matchMedia('(pointer: coarse)').matches ? 'Tap to choose a photo' : 'Drop a photo here, or paste it with Ctrl+V';
const tenang = matchMedia('(prefers-reduced-motion: reduce)');
const WEB = location.pathname.includes('/web/');      // dibuka sebagai situs statis: dibaca di browser (pekerja.js). Lewat app.py: dibaca server lokal
let foto, alamatFoto, hasil, kerja = false, disunting = false, gerak;

function tampil(bagian) {
  $('awal').hidden = bagian !== 'awal';
  $('hasil').hidden = bagian !== 'hasil';
  scrollTo(0, 0);
}

function sibuk(ya) {                     // proses baca terlihat di panggung awal, atau di gambar hasil saat dibaca ulang
  kerja = ya;
  $('taruh').classList.toggle('kerja', ya);
  $('layar').classList.toggle('baca', ya);
  $('intip').hidden = $('sinar').hidden = !ya;
  $('peraga').hidden = ya;
  $('status').textContent = ya ? 'Finding the card and reading its text' : AJAKAN;
  $('kabar').textContent = ya ? 'Reading the card again' : '';
  for (const e of document.querySelectorAll('#pilih, #contoh, #balik, #isian :is(button, input, select)')) e.disabled = ya;
}

function gagal(pesan) {                  // kalau sudah ada hasil, hasil dan suntingannya tetap di layar
  const g = $(hasil && !$('hasil').hidden ? 'galat2' : 'galat');
  g.textContent = pesan;
  g.hidden = false;
}

let pekerja;
async function bacaDiBrowser(blob, putar) {
  const data = await blob.arrayBuffer();
  pekerja ??= new Worker('pekerja.js');
  return new Promise((beres, batal) => {
    const putus = t => { pekerja.terminate(); pekerja = null; batal(t); };      // percobaan berikutnya mulai dari awal
    pekerja.onerror = () => putus('The reader could not start in this browser. Update the browser, then try again.');
    pekerja.onmessage = ({ data: d }) => {
      if (d.kabar) $(hasil && !$('hasil').hidden ? 'kabar' : 'status').textContent = d.kabar;
      else if (d.rusak) putus(d.rusak);
      else if (d.galat) batal(d.galat);
      else beres(d.hasil);
    };
    pekerja.postMessage({ data, putar }, [data]);
  });
}

async function bacaDiServer(blob, putar) {
  let r;
  try { r = await fetch('/baca' + (putar == null ? '' : '?putar=' + putar), { method: 'POST', body: blob }); }
  catch { throw 'The app is not responding. Make sure the "python app.py" terminal window is still running.'; }
  const isi = await r.json().catch(() => ({}));
  if (!r.ok) throw typeof isi.detail === 'string' ? isi.detail : 'The photo could not be read. Check the message in the terminal, then try again.';
  return isi;
}

async function baca(blob, putar) {
  if (kerja) return;
  $('galat').hidden = $('galat2').hidden = true;
  if (blob.size > 15 * 1024 * 1024) return gagal('The photo is larger than 15 MB. Make it smaller, then try again.');
  if (disunting && !confirm('The fields you corrected will be replaced by the new result. Continue?')) return;
  const alamat = blob === foto ? alamatFoto : URL.createObjectURL(blob), dariTombol = document.activeElement;
  $('intip').src = alamat;
  sibuk(true);
  let berhasil = false;
  const jeda = WEB ? 0 : setTimeout(() => $('status').textContent = 'Still reading. Without a graphics card this can take more than ten seconds.', 6000);
  try {
    const isi = await (WEB ? bacaDiBrowser : bacaDiServer)(blob, putar);
    if (alamat !== alamatFoto) { URL.revokeObjectURL(alamatFoto); foto = blob; alamatFoto = alamat; }
    hasil = isi;
    disunting = false;
    berhasil = true;
    await tampilkan();
  } catch (e) {
    if (typeof e !== 'string') console.error(e);
    gagal(typeof e === 'string' ? e : 'The photo could not be read. Reload the page, then try again.');
  } finally {
    clearTimeout(jeda);
    sibuk(false);
    if (alamat !== alamatFoto) URL.revokeObjectURL(alamat);
    (berhasil ? $('hasil') : dariTombol).focus({ preventScroll: true });
  }
}

async function tampilkan() {
  $('asli').src = alamatFoto;
  $('gambar').src = hasil.kartu;
  await Promise.all([$('asli').decode(), $('gambar').decode()]).catch(() => {});
  tampil('hasil');
  pesan();
  $('baris').replaceChildren(...hasil.isi.map(baris));
  $('kabar').textContent = '';
  lihat(true);
  tegakkan();
}

/* Kartu berangkat dari letaknya di foto, lalu berputar sampai tegak. Tiap langkah dihitung sebagai perspektif penuh. */
function tegakkan() {
  cancelAnimationFrame(gerak);
  const el = $('lurus'), w = el.offsetWidth, h = el.offsetHeight, [fw, fh] = hasil.ukuran_foto;
  $('asli').style.opacity = '';
  if (tenang.matches || !hasil.ketemu) return;
  const s = Math.min(w / fw, h / fh), ox = (w - fw * s) / 2, oy = (h - fh * s) / 2;
  const q = hasil.sudut.map(([x, y]) => [x * s + ox, y * s + oy]);
  const c = [0, 1].map(i => q.reduce((a, p) => a + p[i], 0) / 4), sudut = hasil.miring * Math.PI / 180;
  const putar = ([x, y], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  const dari = q.map(p => putar([p[0] - c[0], p[1] - c[1]], -sudut)), ke = [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]];
  const mulai = performance.now() + 350, lama = 1100;
  const langkah = kini => {
    const n = Math.min(1, Math.max(0, (kini - mulai) / lama)), t = n < .5 ? 4 * n ** 3 : 1 - (2 - 2 * n) ** 3 / 2, u = 1 - t;
    const titik = ke.map((k, i) => putar([dari[i][0] * u + k[0] * t, dari[i][1] * u + k[1] * t], sudut * u))
      .map(p => [p[0] + c[0] * u + w / 2 * t, p[1] + c[1] * u + h / 2 * t]);
    const luber = Math.max(1, ...titik.map(([x, y]) => Math.max(Math.abs(x - w / 2) / (w / 2), Math.abs(y - h / 2) / (h / 2))));
    const muat = titik.map(([x, y]) => [w / 2 + (x - w / 2) / luber, h / 2 + (y - h / 2) / luber]);      // selama berputar tetap di dalam bingkai
    el.style.transform = n < 1 ? matriks(w, h, muat) : '';
    $('asli').style.opacity = u;
    if (n < 1) gerak = requestAnimationFrame(langkah);
  };
  langkah(performance.now());
}

/* matrix3d yang memetakan persegi panjang w x h ke empat titik */
function matriks(w, h, [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]) {
  const dx1 = x1 - x2, dx2 = x3 - x2, dx3 = x0 - x1 + x2 - x3, dy1 = y1 - y2, dy2 = y3 - y2, dy3 = y0 - y1 + y2 - y3;
  const d = dx1 * dy2 - dx2 * dy1, g = (dx3 * dy2 - dx2 * dy3) / d, k = (dx1 * dy3 - dx3 * dy1) / d;
  return `matrix3d(${[(x1 - x0 + g * x1) / w, (y1 - y0 + g * y1) / w, 0, g / w, (x3 - x0 + k * x3) / h, (y3 - y0 + k * y3) / h, 0, k / h, 0, 0, 1, 0, x0, y0, 0, 1]})`;
}

function pesan() {
  const p = [], kecil = hasil.lebar < hasil.lebar_min;
  if (hasil.terbaca < 3) p.push(['awas', 'The text on the card could not be read.' + (kecil || hasil.buram ? '' : ' Try a clearer photo.')]);
  if (kecil) p.push(['awas', `The card is only ${hasil.lebar} pixels wide in this photo and needs about ${hasil.lebar_min} to be read reliably. Take the photo again from closer up.`]);
  if (hasil.buram && !kecil) p.push(['awas', 'The text is not sharp enough. Hold the camera still, tap the card to focus, then take the photo again.']);
  if (hasil.silau) p.push(['awas', 'There is glare on the text. Tilt the card slightly or move away from the light.']);
  if (!hasil.ketemu) p.push(['awas', 'The card edges were not found, so the whole photo was read.']);
  if (hasil.jumlah > 1) p.push(['', `There are ${hasil.jumlah} cards in the photo. The largest one was read.`]);
  const cek = hasil.isi.filter(i => i.cek).length;
  if (hasil.terbaca >= 3) {
    if (cek) p.push(['', `${cek} ${cek === 1 ? 'field needs' : 'fields need'} checking against the card.`]);
    if (hasil.isi.find(i => i.kunci === 'nik').cocok) p.push(['cocok', 'The NIK matches the birth date and sex.']);
  }
  $('pesan').replaceChildren(...p.map(([kelas, t]) => Object.assign(document.createElement('p'), { className: kelas, textContent: t })));
}

const LEBAR = ['nik', 'nama', 'tempat_tgl_lahir', 'alamat', 'pekerjaan', 'berlaku_hingga'];
function baris(i, n) {
  const d = document.createElement('div'), label = document.createElement('label'), input = document.createElement(i.pilihan ? 'select' : 'input');
  d.className = ['isi', i.kunci === 'nik' && 'nik', LEBAR.includes(i.kunci) && 'lebar', i.cek && 'cek'].filter(Boolean).join(' ');
  d.style.animationDelay = (tenang.matches ? 0 : 900 + n * 45) + 'ms';
  Object.assign(label, { htmlFor: i.kunci, textContent: i.label });
  if (i.pilihan) input.append(new Option('Select', ''), ...i.pilihan.map(p => new Option(p === '-' ? '- (blank on the card)' : p, p)));
  else Object.assign(input, { placeholder: 'Not readable', spellcheck: false });
  Object.assign(input, { id: i.kunci, value: i.nilai });
  if (i.kunci === 'nik') input.inputMode = 'numeric';
  d.append(label, input);
  if (i.cek) {
    const s = Object.assign(document.createElement('small'), { id: 'cek-' + i.kunci, textContent: i.cek });
    input.setAttribute('aria-describedby', s.id);
    d.append(s);
  }
  input.onfocus = () => sorot(i.kunci);
  input.oninput = () => {              // sudah dibetulkan orang, jadi peringatan mesin tidak berlaku lagi
    i.nilai = input.value; disunting = true;
    d.classList.remove('cek'); d.querySelector('small')?.remove(); input.removeAttribute('aria-describedby');
    if (['nik', 'tempat_tgl_lahir', 'jenis_kelamin'].includes(i.kunci)) document.querySelector('#pesan .cocok')?.remove();
  };
  return d;
}

function sorot(kunci) {
  if ($('lihat-lurus').getAttribute('aria-pressed') !== 'true') lihat(true);
  for (const r of $('tanda').children) r.classList.toggle('pilih', r.dataset.kunci === kunci);
}

function lihat(lurus) {
  cancelAnimationFrame(gerak);
  $('lihat-lurus').setAttribute('aria-pressed', lurus);
  $('lihat-asli').setAttribute('aria-pressed', !lurus);
  $('lurus').style.transform = '';
  $('lurus').classList.toggle('pudar', !lurus);
  $('asli').style.opacity = lurus ? 0 : 1;
  const tanda = $('tanda'), tepi = $('tepi'), [fw, fh] = hasil.ukuran_foto;
  tanda.setAttribute('viewBox', `0 0 ${hasil.ukuran_kartu.join(' ')}`);
  tepi.setAttribute('viewBox', `0 0 ${fw} ${fh}`);
  tanda.replaceChildren(...hasil.isi.filter(i => i.kotak).map(i => {
    const r = document.createElementNS(SVG, 'rect'), [a, b, c, d] = i.kotak;
    for (const [k, v] of Object.entries({ x: a - 8, y: b - 4, width: c - a + 16, height: d - b + 8, rx: 6 })) r.setAttribute(k, v);
    r.dataset.kunci = i.kunci;
    r.onclick = () => $(i.kunci).focus();
    return r;
  }));
  tepi.replaceChildren();
  if (!lurus && hasil.ketemu) {
    const p = document.createElementNS(SVG, 'polygon');
    p.setAttribute('points', hasil.sudut.join(' '));
    p.setAttribute('stroke-width', Math.max(fw, fh) / 130);
    tepi.append(p);
  }
  const m = Math.abs(hasil.miring);
  $('ket').textContent = !lurus ? (hasil.ketemu ? 'The red outline marks the card that was found.' : 'The card edges were not found in this photo.')
    : (m > 2 ? `Rotated ${m}° to stand upright. ` : 'The card was already upright in the photo. ') + 'Click text on the card to open its field.';
}

const aman = t => /^\s*[=+\-@]/.test(t) && t !== '-' ? "'" + t : t;       // jangan sampai dibaca sebagai rumus
function unduhCsv() {
  const kutip = t => '"' + t.replaceAll('"', '""') + '"';
  const teks = '\ufeff' + [hasil.isi.map(i => kutip(i.label)), hasil.isi.map(i =>
    kutip(i.kunci === 'nik' && /^\d+$/.test(i.nilai) ? `="${i.nilai}"` : aman(i.nilai)))].map(b => b.join(';')).join('\r\n');
  const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob([teks], { type: 'text/csv' })), download: 'ktp.csv' });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  $('kabar').textContent = 'CSV downloaded.';
}

$('pilih').onclick = $('taruh').onclick = () => { if (!kerja) $('berkas').click(); };
$('berkas').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) baca(f); };
$('contoh').onclick = async () => {
  let b;
  try { b = await (await fetch('contoh.jpg')).blob(); }
  catch { return gagal(WEB ? 'The sample card could not be downloaded. Check your internet connection, then try again.' : 'The app is not responding. Make sure the "python app.py" terminal window is still running.'); }
  baca(b);
};
$('lihat-lurus').onclick = () => lihat(true);
$('lihat-asli').onclick = () => lihat(false);
$('balik').onclick = () => baca(foto, (hasil.arah + 180) % 360);
$('csv').onclick = unduhCsv;
$('ulang').onclick = () => {
  if (disunting && !confirm('The fields you corrected will be lost. Continue?')) return;
  disunting = false;
  tampil('awal');
  $('pilih').focus();
};
$('isian').onsubmit = async e => {
  e.preventDefault();
  try {
    await navigator.clipboard.writeText(hasil.isi.map(i => `${i.label}: ${i.nilai}`).join('\n'));
    $('kabar').textContent = 'All fields copied.';
  } catch { $('kabar').textContent = 'The browser blocked copying. Use Download CSV instead.'; }
};

$('status').textContent = AJAKAN;
let dalam = 0;                          // foto bisa ditaruh di mana saja di halaman
addEventListener('dragenter', e => { e.preventDefault(); dalam++; if (!kerja) { $('taruh').classList.add('siap'); $('status').textContent = 'Release the photo here'; } });
addEventListener('dragleave', () => { if (--dalam <= 0) { dalam = 0; $('taruh').classList.remove('siap'); if (!kerja) $('status').textContent = AJAKAN; } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => {
  e.preventDefault(); dalam = 0; $('taruh').classList.remove('siap');
  const f = e.dataTransfer.files[0];
  if (f) baca(f);
});
addEventListener('paste', e => { const f = e.clipboardData.files[0]; if (f) baca(f); });

function tema(gelap) {
  document.documentElement.style.colorScheme = gelap ? 'dark' : 'light';
  $('tema').textContent = gelap ? 'Light mode' : 'Dark mode';
}
let gelap = true;
try { gelap = localStorage.tema !== 'terang'; } catch {}
tema(gelap);
$('tema').onclick = () => { gelap = !gelap; tema(gelap); try { localStorage.tema = gelap ? 'gelap' : 'terang'; } catch {} };
