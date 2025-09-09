# PeopleSorter 👥📸

Automatically group and sort photos of people using **face recognition + machine learning**.  
Give it a folder of images, and it will cluster faces into per-person folders, with optional contact sheets for quick browsing.

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/build-passing-brightgreen" alt="Build">
</p>

---

## ✨ Features
- **Face detection & embedding** with [InsightFace](https://github.com/deepinsight/insightface) (ArcFace, 512-D).
- **Unsupervised clustering** using [HDBSCAN](https://hdbscan.readthedocs.io/en/latest/) → automatically finds people without needing labels.
- **Output per person** → photos copied into `person_000`, `person_001`, …, plus a `person_noise` folder for outliers.
- **Contact sheets** → each cluster gets a `contact_sheet.jpg` thumbnail grid for easy visual verification.
- **Flexible copy modes** → choose to copy, hardlink, or move the original files.
- Works with most image formats (`.jpg`, `.png`, `.bmp`, `.tif`, …).

---

## 🛠 Installation

### 1. Clone & enter project
```bash
git clone https://github.com/yourname/people-sorter.git
cd people-sorter
```

### 2. Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows PowerShell
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install insightface onnxruntime hdbscan scikit-learn opencv-python pillow tqdm numpy
```

---

## 🚀 Usage

Put your photos in a folder, then run:

```bash
python people_sorter.py \
  --input ./photos \
  --output ./Sorted \
  --min-facesize 40 \
  --min-cluster-size 6 \
  --contact-sheet
```

### Arguments
- `--input` : Path to folder with images  
- `--output` : Path where results will be written  
- `--min-facesize` : Ignore faces smaller than this (default 40 px)  
- `--min-cluster-size` : Minimum number of faces in a cluster (default 6)  
- `--contact-sheet` : Save a thumbnail grid for each person  
- `--copy-mode` : `copy` (default), `link`, or `move`  

---

## 📂 Example Output

```
Sorted/
  person_000/
    contact_sheet.jpg
    IMG_001.jpg
    IMG_045.jpg
  person_001/
    contact_sheet.jpg
    IMG_010.jpg
  person_noise/
    IMG_099.jpg
```

---

## 🧠 How it works
1. Detect faces and compute 512-D **ArcFace embeddings** with InsightFace.  
2. Cluster embeddings using **HDBSCAN** (Euclidean distance).  
3. Copy/move photos into per-person folders.  
4. (Optional) Generate a contact sheet with thumbnails per cluster.  

---

## 🚧 Future Ideas
- Few-shot **naming** (label 2–3 faces, auto-name the rest with KNN).  
- Streamlit UI for **interactive labeling & correction**.  
- Export embeddings + clusters as JSON for further ML experiments.  
- Add support for **video files** (auto-extract keyframes & cluster).  

---

## 🙌 Credits
- [InsightFace](https://github.com/deepinsight/insightface) for embeddings  
- [HDBSCAN](https://hdbscan.readthedocs.io/en/latest/) for clustering  
- Inspired by the “People” feature in Google Photos / Apple Photos  

---

## 📜 License
This project is licensed under the [MIT License](LICENSE).  
Feel free to use, modify, and share.
