# ID Card Reader: Indonesian KTP Segmentation, Rectification, and OCR

[Bahasa Indonesia](README.id.md)

A local app that finds a KTP in a photo, straightens it, works out which side is up, and fills in 14 editable fields. The interface is in English; field values stay as printed on the card.

## Key findings
Tested on a fictional sample card (13 fields, one photo per condition, card 900 pixels wide unless stated, spaces and punctuation ignored):

| Photo | Original pipeline | This pipeline |
|---|---|---|
| Rotated 0°, 20°, 45°, 315° | 12 of 13 | 13 of 13 |
| Rotated 70°, 90°, 135°, 180°, 225° | 0 of 13 | 13 of 13 |
| Rotated 270° | 11 of 13 | 13 of 13 |
| Card 450 pixels wide | 11 of 13 | 13 of 13 |
| Card 350 pixels wide | 6 of 13 | 8 of 13 |

The original pipeline already ran OCR on the rotated card, but it guessed the direction. A card that is too small in the photo cannot be rescued by rotating it.

## Run locally
Requires Python 3.10 or later.

```
pip install -r requirements.txt
python app.py
```

Open http://localhost:8000. EasyOCR downloads its models on the first run. For an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org.

Tests: `python -m unittest`

## Reading the result
- **Read by OCR** shows the straightened card. **Original photo** shows where the card was found.
- Click text on the card to open its field.
- Fields with a red border need checking against the card.
- Blood type, sex, religion, marital status, and nationality can only be filled from a list. Blood type is `-` when the card shows no letter.
- A slash in the address that was read as a letter (`BLOK BL8`) is restored to `BLOK B/8` and flagged for checking.
- District and village are matched to the closest official pair in the region list, using the NIK prefix as a hint. If nothing is close enough, the original reading is kept.
- The app says when the card is too small, the print is not sharp enough, or there is glare.
- **The NIK matches the birth date and sex** means the NIK has 16 digits and agrees with the birth date and sex. It does not prove that the card is genuine.
- **Still upside down, rotate 180°** reads the card again the other way up.

## Limitations
- The table uses a simulated card with clean print. Accuracy on real cards has not been measured.
- The card needs to be about 450 pixels wide in the photo.
- Photos are processed on this computer and are not saved. A KTP holds personal data, so use it only with the holder's consent.

Files: `app.py` (server), `ktp.py` (reading pipeline), `contoh.py` (fictional card), `wilayah.csv.gz` (region codes and names), `web/` (interface), `ktp_segmentation_ocr.ipynb` (training). Fonts: Familjen Grotesk and Atkinson Hyperlegible, SIL OFL 1.1. Region data: [cahyadsn/wilayah](https://github.com/cahyadsn/wilayah) (MIT), following Kepmendagri 300.2.2-2430 of 2025.

Photo quality check inspired by [docuSnap](https://github.com/petermartis/docuSnap) (MIT) and the [iApp eKYC SDK](https://github.com/iapp-technology/iapp-ekyc-sdk) (Apache-2.0).
