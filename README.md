# ocr_tensor

Read a scanned PDF or an image, recognize the characters, and write DOCX.

Detection and recognition are separate:

- **YOLO12** finds text regions when you pass a checkpoint that was trained on documents. The official `yolo12n.pt` / `yolo12s.pt` files detect COCO objects (person, car, and so on). Those weights are rejected so they are not treated as text.
- Until that checkpoint is in place, a page segmenter finds the words.
- A **TensorFlow CRNN** reads each word. The trained head covers Latin letters, digits, punctuation, accents, and Turkish letters. After recognition, lookalike fixes correct `1`/`l`/`i` and `0`/`O`, split `ofthe` back into `of the`, and drop rare marks that were inserted into plain English. On the Ecology book that recovery matches about 93 percent of the Abby words. Greek, Cyrillic, Arabic, Hebrew, Indic, Thai, Tamil, Hangul, Georgian, Armenian, and the listed CJK characters are registered in `ocr_tensor/script_chars.py` for script-specific training; they are not forced into the Latin head, which is what was spraying `?` and `?` through English.

## Install

```powershell
cd D:\ocr\ocr_tensor
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train the character model once (CPU, about half an hour):

```powershell
.\.venv\Scripts\python.exe -m ocr_tensor.train_latin
```

Weights land in `models\crnn_latin.weights.h5`.

## Convert

```powershell
.\convert.bat "D:\path\to\scan.pdf"
.\.venv\Scripts\python.exe convert.py "D:\path\to\page.png" --max-pages 1
```

Output:

```
output\<name>\<name>.docx
output\<name>\<name>.txt
output\<name>\pages\<name>_page_0001.docx
```

## YOLO12 text weights

```powershell
.\convert.bat "scan.pdf" --detector yolo12 --yolo-weights D:\models\yolo12-text.pt
```

`auto` (the default) uses `models\yolo12-text.pt` when that file exists, and the page segmenter otherwise.
