import numpy as np
import cv2
from pathlib import Path
import scipy.io as sio

prepared_path = Path('/home/data/wjc_data/columbia_prepare')
mean_dir = Path('/home/data/wjc_data/src/data/')
mean_dir.mkdir(exist_ok=True)


def compute_mean(folder):
    imgs = []
    train_dir = prepared_path / 'train'
    for subj in train_dir.iterdir():
        subdir = subj / folder
        for img_path in subdir.glob('*.jpg'):
            img = cv2.imread(str(img_path))
            img = cv2.resize(img, (224, 224))
            imgs.append(img.astype(np.float32) / 255.0)

    if not imgs:
        raise ValueError(f"No images found in {train_dir / folder}")

    stack = np.stack(imgs)
    mean_img = stack.mean(axis=0)
    return (mean_img * 255).astype(np.uint8)


# Compute and save
for name in ['face', 'left_eye', 'right_eye']:
    mean_img = compute_mean(name)
    sio.savemat(mean_dir / f'mean_{name}_224.mat', {'image_mean': mean_img})
    print(f"Saved mean_{name}_224.mat")

print("Columbia mean files ready!")
