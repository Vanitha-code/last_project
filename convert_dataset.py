import os
import cv2
import numpy as np
import shutil
import random

DATASET_ROOT = r"C:\Users\VANITHA\Downloads\Flood Amateur Video for Semantic Segmentation Dataset\flood_dataset"
OUTPUT_ROOT = r"C:\Users\VANITHA\YOLOv8-Flood-Segmentation-main\flood_last\yolo_dataset"

def convert():
    print("Starting conversion...")
    if os.path.exists(OUTPUT_ROOT):
        shutil.rmtree(OUTPUT_ROOT)
    os.makedirs(OUTPUT_ROOT)

    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_ROOT, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_ROOT, split, 'labels'), exist_ok=True)

    img_dir = os.path.join(DATASET_ROOT, "images")
    ann_dir = os.path.join(DATASET_ROOT, "annotations")

    all_pairs = []

    # Gather all file pairs
    for folder in os.listdir(img_dir):
        img_folder = os.path.join(img_dir, folder)
        ann_folder = os.path.join(ann_dir, folder)
        
        if not os.path.isdir(img_folder) or not os.path.isdir(ann_folder):
            continue
            
        for img_name in os.listdir(img_folder):
            if not img_name.endswith('.jpg'):
                continue
                
            # e.g., 2022111801_000.jpg -> 2022111801_bintang_000.png
            base = img_name.replace('.jpg', '')
            parts = base.split('_')
            if len(parts) != 2:
                continue
                
            ann_name_bintang = f"{parts[0]}_bintang_{parts[1]}.png"
            ann_name_exact = f"{parts[0]}_{parts[1]}.png"
            
            img_path = os.path.join(img_folder, img_name)
            
            ann_path_bintang = os.path.join(ann_folder, ann_name_bintang)
            ann_path_exact = os.path.join(ann_folder, ann_name_exact)
            
            if os.path.exists(ann_path_bintang):
                all_pairs.append((img_path, ann_path_bintang))
            elif os.path.exists(ann_path_exact):
                all_pairs.append((img_path, ann_path_exact))

    # Shuffle and split
    # limit to max 1000 for training just to keep this fast but decent
    # all_pairs = all_pairs[:1000]
    random.shuffle(all_pairs)
    
    # 🔥 LITTLE TRAINING ONLY: Pick exactly 100 random images to train instantly
    all_pairs = all_pairs[:100]
    
    split_idx = int(0.8 * len(all_pairs))
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]

    print(f"Total pairs found: {len(all_pairs)}")
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")

    # Flood color in BGR is [255, 221, 51]
    FLOOD_COLOR = np.array([255, 221, 51])

    def process_split(pairs, split_name):
        for idx, (ipath, apath) in enumerate(pairs):
            if idx % 100 == 0:
                print(f"[{split_name}] Processed {idx}/{len(pairs)}")
                
            mask = cv2.imread(apath, cv2.IMREAD_COLOR)
            if mask is None:
                continue

            # Create binary mask where color matches Floods
            bin_mask = cv2.inRange(mask, FLOOD_COLOR, FLOOD_COLOR)
            
            contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            h, w = bin_mask.shape
            lines = []
            for cnt in contours:
                # ignore tiny contours
                if cv2.contourArea(cnt) < 50:
                    continue
                
                # YOLO format: class x1 y1 x2 y2 ...
                # normalize coordinates
                poly = cnt.flatten()
                norm_poly = []
                for i in range(0, len(poly), 2):
                    nx = poly[i] / w
                    ny = poly[i+1] / h
                    norm_poly.append(f"{nx:.5f} {ny:.5f}")
                
                if len(norm_poly) >= 3:
                    lines.append("0 " + " ".join(norm_poly))
            
            if len(lines) > 0:
                # only copy image if there is water, or copy all? copy all is fine but we save time by saving only images w/ water
                img_out_path = os.path.join(OUTPUT_ROOT, split_name, 'images', os.path.basename(ipath))
                shutil.copy(ipath, img_out_path)
                
                txt_out_path = os.path.join(OUTPUT_ROOT, split_name, 'labels', os.path.basename(ipath).replace('.jpg', '.txt'))
                with open(txt_out_path, "w") as f:
                    f.write("\n".join(lines))

    process_split(train_pairs, 'train')
    process_split(val_pairs, 'val')

    # Create data.yaml
    yaml_path = os.path.join(OUTPUT_ROOT, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"train: {os.path.join(OUTPUT_ROOT, 'train', 'images')}\n")
        f.write(f"val: {os.path.join(OUTPUT_ROOT, 'val', 'images')}\n\n")
        f.write("nc: 1\n")
        f.write("names: ['water']\n")
        
    print("Conversion completed successfully!")

if __name__ == '__main__':
    convert()
