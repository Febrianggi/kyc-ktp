# ID Card Reader: Indonesian KTP Segmentation, Rectification, and OCR

[Bahasa Indonesia](README.id.md)

**Open the app: https://febrianggi.github.io/kyc-ktp/**

An app that finds a KTP in a photo, straightens it, works out which side is up, and fills in 14 editable fields. The interface is in English; field values stay as printed on the card. It runs in the browser, or on your own computer with Python, and both give the same result.

## Key findings
The general text reader (EasyOCR) was replaced by two small models trained only on generated KTP cards. They read much smaller cards, and the models shrank from 143 MB to 13 MB.

Share of fields read exactly right on generated cards that were not used for training (20 cards, 14 fields each, spaces and full stops ignored):

| Card width in the photo | EasyOCR version | This version |
|---|---|---|
| 205 pixels | 1% | 62% |
| 300 pixels | 5% | 90% |

These cards come from the same generator as the training cards, which are blurred, compressed and tilted on purpose, so this version has an advantage in this table. On a separate fictional card (`contoh.py`), this version read 13 of 13 fields at ten rotations (900 pixels wide) and at 450, 350 and 250 pixels.

On 60 cards 450 pixels wide, 11 of 840 fields were wrong without a warning. At 205 pixels it was 5 of 840, because far more fields are flagged there.

## Use it in the browser
1. Open https://febrianggi.github.io/kyc-ktp/.
2. Select **Choose a KTP photo**, or **Try the sample card** for a fictional card.
3. Wait while the reader downloads, about 27 MB the first time.
4. Check the form against the card, then use **Copy all** or **Download CSV**.

The photo is read inside the page and is not uploaded.

## Run locally
Requires Python 3.10 or later.

```
pip install -r requirements.txt
python app.py
```

Open http://localhost:8000. A graphics card is not needed. Tests: `python -m unittest`.

To run the browser version locally: `python -m http.server 8000`, then open http://localhost:8000.

## Reading the result
- **Read by OCR** shows the straightened card. **Original photo** shows where the card was found.
- Click text on the card to open its field.
- Fields with a red border need checking against the card.
- Blood type, sex, religion, marital status, and nationality can only be filled from a list. Blood type is `-` when the card shows no letter.
- Common Indonesian names, city names and official occupations get a small advantage when the print is ambiguous. Such fields are flagged when the photo does not settle them.
- District and village are matched to the closest official pair in the region list, using the NIK prefix as a hint. If nothing is close enough, the original reading is kept.
- The app says when the card is too small, the print is not sharp enough, or there is glare.
- **The NIK matches the birth date and sex** means the NIK has 16 digits and agrees with the birth date and sex. It does not prove that the card is genuine.
- **Still upside down, rotate 180°** reads the card again the other way up.

## Limitations
- The reading models have only seen generated cards. Accuracy on real cards has not been measured.
- The card should be at least 300 pixels wide in the photo. Below that, some letters and digits cannot be told apart, so more fields are flagged.
- Photos are processed on your device and are not uploaded or saved. A KTP holds personal data, so use it only with the holder's consent.

Files: `app.py` (server), `ktp.py` (reading pipeline), `contoh.py` (fictional card), `wilayah.csv.gz` (region codes and names), `web/` (interface), `web/pekerja.js` (browser version), `web/model/` (three models: card outline, row positions, row text), `latih/` (card generator and training of the last two models), `ktp_segmentation_ocr.ipynb` (training of the card outline model, `best_ktp_seg.pt`). Fonts: Familjen Grotesk and Atkinson Hyperlegible, SIL OFL 1.1. Region data: [cahyadsn/wilayah](https://github.com/cahyadsn/wilayah) (MIT), following Kepmendagri 300.2.2-2430 of 2025.

The models run with [ONNX Runtime](https://onnxruntime.ai), and the browser version runs the Python code with [Pyodide](https://pyodide.org). Photo quality check inspired by [docuSnap](https://github.com/petermartis/docuSnap) (MIT) and the [iApp eKYC SDK](https://github.com/iapp-technology/iapp-ekyc-sdk) (Apache-2.0).
