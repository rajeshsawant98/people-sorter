#!/usr/bin/env python3
import argparse, os, shutil, math, json
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
from PIL import Image, ImageDraw
from tqdm import tqdm

import insightface
from insightface.app import FaceAnalysis
from hdbscan import HDBSCAN

def iter_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p

def load_rgb(path: Path, max_side=1600):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None, 1.0
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img, scale

def make_contact_sheet(out_path: Path, faces_rgb, thumb=128, cols=12):
    if not faces_rgb:
        return
    rows = math.ceil(len(faces_rgb) / cols)
    sheet = Image.new("RGB", (cols*thumb, rows*thumb), (30,30,30))
    for i, f in enumerate(faces_rgb):
        y, x = divmod(i, cols)
        f = Image.fromarray(f).resize((thumb, thumb), Image.Resampling.LANCZOS)
        sheet.paste(f, (x*thumb, y*thumb))
    sheet.save(out_path)

def crop_face(img_rgb, box, pad=0.15):
    top, right, bottom, left = box
    h, w = img_rgb.shape[:2]
    bw, bh = right-left, bottom-top
    pad_x, pad_y = int(bw*pad), int(bh*pad)
    l = max(0, left - pad_x)
    r = min(w, right + pad_x)
    t = max(0, top - pad_y)
    b = min(h, bottom + pad_y)
    return img_rgb[t:b, l:r]

def main():
    ap = argparse.ArgumentParser(description="Group photos by person using InsightFace + HDBSCAN")
    ap.add_argument("--input", required=True, type=Path, help="Folder with photos")
    ap.add_argument("--output", required=True, type=Path, help="Output folder (clusters)")
    ap.add_argument("--min-facesize", type=int, default=40, help="Ignore faces smaller than this (px)")
    ap.add_argument("--det-size", type=int, default=640, help="Detector input size (square)")
    ap.add_argument("--min-cluster-size", type=int, default=6, help="HDBSCAN min cluster size")
    ap.add_argument("--copy-mode", default="copy", choices=["copy","link","move"], help="How to write images")
    ap.add_argument("--contact-sheet", action="store_true", help="Write contact_sheet.jpg per cluster")
    ap.add_argument("--max-side", type=int, default=1600, help="Max image side for processing (speedup)")
    ap.add_argument("--save-manifest", action="store_true", help="Dump manifest.json")
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    # Init InsightFace (ArcFace embeddings + detector)
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(args.det_size, args.det_size))

    img_paths = list(iter_images(args.input))
    if not img_paths:
        print("No images found in input.")
        return

    faces = []  # records: dict(image_path, face_box=(t,r,b,l), embedding=np(512,), thumb_rgb=np)
    image_to_faces = defaultdict(list)

    print(f"Scanning {len(img_paths)} images for faces…")
    for img_path in tqdm(img_paths):
        img_rgb, scale = load_rgb(img_path, max_side=args.max_side)
        if img_rgb is None: 
            continue
        dets = app.get(img_rgb)  # returns faces with .bbox and .normed_embedding
        if not dets: 
            continue
        for d in dets:
            x1,y1,x2,y2 = map(int, d.bbox)  # [x1,y1,x2,y2]
            w, h = x2-x1, y2-y1
            if w < args.min_facesize or h < args.min_facesize:
                continue
            enc = d.normed_embedding.astype(np.float32)  # 512-D
            box_trbl = (y1, x2, y2, x1)  # (top, right, bottom, left)
            thumb = crop_face(img_rgb, box_trbl, pad=0.20)
            rec = {
                "image_path": str(img_path),
                "face_box": box_trbl,
                "embedding": enc,
                "thumb": thumb,
            }
            idx = len(faces)
            faces.append(rec)
            image_to_faces[img_path].append(idx)

    if not faces:
        print("No faces found.")
        return

    X = np.stack([f["embedding"] for f in faces], axis=0)
    # HDBSCAN is great for variable densities; Euclidean suits ArcFace
    clusterer = HDBSCAN(min_cluster_size=args.min_cluster_size, metric="euclidean")
    labels = clusterer.fit_predict(X)  # -1 = noise

    # Organize faces by cluster
    cl2idxs = defaultdict(list)
    for i, lab in enumerate(labels):
        cl2idxs[lab].append(i)

    # Create folders and write images
    print("Writing grouped photos…")
    for lab, idxs in tqdm(cl2idxs.items()):
        out_dir = args.output / (f"person_{lab:03d}" if lab >= 0 else "person_noise")
        out_dir.mkdir(parents=True, exist_ok=True)

    seen_pairs = set()
    for lab, idxs in cl2idxs.items():
        out_dir = args.output / (f"person_{lab:03d}" if lab >= 0 else "person_noise")
        # Copy images (one per source image per cluster even if multiple faces)
        for i in idxs:
            src = Path(faces[i]["image_path"])
            key = (str(src), str(out_dir))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            dest = out_dir / src.name
            if args.copy_mode == "copy":
                if not dest.exists():
                    shutil.copy2(src, dest)
            elif args.copy_mode == "link":
                if not dest.exists():
                    try: os.link(src, dest)
                    except Exception: shutil.copy2(src, dest)
            else:  # move
                if not dest.exists():
                    shutil.move(src, dest)

        # Optional contact sheet of faces in this cluster
        if args.contact_sheet and lab >= 0:
            thumbs = [faces[i]["thumb"] for i in idxs if faces[i]["thumb"] is not None]
            if thumbs:
                make_contact_sheet(out_dir / "contact_sheet.jpg", thumbs, thumb=140, cols=10)

    # Manifest (optional)
    if args.save_manifest:
        manifest = []
        for i, f in enumerate(faces):
            manifest.append({
                "id": i,
                "image_path": f["image_path"],
                "face_box": f["face_box"],
                "cluster": int(labels[i]),
            })
        with open(args.output / "manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=2)

    # Summary
    counts = {lab: len(idxs) for lab, idxs in cl2idxs.items()}
    persons = sorted([lab for lab in counts.keys() if lab >= 0])
    print(f"\nClusters formed: {len(persons)} persons (+ noise={counts.get(-1,0)} faces)")
    for lab in persons[:30]:
        print(f"  person_{lab:03d}: {counts[lab]} faces")
    if len(persons) > 30:
        print(f"  …and {len(persons)-30} more")

if __name__ == "__main__":
    main()