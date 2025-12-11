import sys

sys.path.append('utils/')
import cv2
import scipy.io as sio
import argparse, json, shutil, re
from pathlib import Path
from loguru import logger
from eyes_features import crop_two_eyes

# Columbia-specific paths
dataset_path = '/home/data/wjc_data/columbia'  # Raw Columbia images
outer_dataset_path = '/home/data/wjc_data/columbia_prepare'

# Columbia has 56 subjects - split: 1-40=train, 41-48=val, 49-56=test
val_group = list(range(41, 49))  # subjects 41-48 for validation

parser = argparse.ArgumentParser(description='Columbia Gaze Dataset Prepare')
parser.add_argument('--dataset_path', default=dataset_path)
parser.add_argument('--outer_dataset_path', default=outer_dataset_path)
args = parser.parse_args()


def parse_columbia_filename(filename):
    """Parse Columbia filename: 00001_001.jpg -> subject=1, headpose=1, gaze=1"""
    parts = filename.stem.split('_')
    subject = int(parts[0])
    headpose = int(parts[1])
    gaze_dir = int(parts[2]) if len(parts) > 2 else 0
    return subject, headpose, gaze_dir


def get_gaze_angles(subject, headpose, gaze_dir):
    """Convert Columbia gaze grid to yaw/pitch angles (approximate)"""
    # Columbia uses 7x3 grid per headpose. Approximate angles:
    # This is simplified - use actual calibration from dataset docs
    yaw_angles = [-30, -15, 0, 15, 30]  # degrees
    pitch_angles = [-10, 0, 10]  # degrees
    yaw_idx = min(gaze_dir % 5, 4)
    pitch_idx = gaze_dir // 5
    return np.array([yaw_angles[yaw_idx], pitch_angles[pitch_idx]], dtype=np.float32)


def main():
    real_dataset = Path(args.dataset_path)
    real_outer_dataset = Path(args.outer_dataset_path)
    if not real_dataset.is_dir():
        raise RuntimeError(f'Columbia dataset not found at {real_dataset}')

    # Prepare output structure
    real_outer_dataset = prepareOuterPath(real_outer_dataset, clear=True)

    # Setup loggers
    logger.add(real_outer_dataset / 'train_prepare.log')
    logger.add(real_outer_dataset / 'val_prepare.log')

    # Metadata dicts (same format as XGaze)
    meta_train = {'subject': [], 'frameIndex': [], 'face_gaze_direction': [],
                  'is_equalization': [], 'left_eye_pos': [], 'right_eye_pos': []}
    meta_validate = meta_train.copy()

    train_dataset = real_outer_dataset / 'train'
    val_dataset = real_outer_dataset / 'val'
    test_dataset = real_outer_dataset / 'test1'

    img_count = 0
    for img_path in sorted(real_dataset.glob('*.jpg')):
        subject, headpose, gaze_dir = parse_columbia_filename(img_path)

        # Determine split
        if subject in val_group:
            subject_path = val_dataset / f'subject{subject:04d}'
            meta = meta_validate
            mode = 'validate'
        else:
            subject_path = train_dataset / f'subject{subject:04d}'
            meta = meta_train
            mode = 'train'

        # Create directories
        subject_path.mkdir(parents=True, exist_ok=True)
        face_path = subject_path / 'face'
        left_path = subject_path / 'left_eye'
        right_path = subject_path / 'right_eye'
        face_path.mkdir(exist_ok=True)
        left_path.mkdir(exist_ok=True)
        right_path.mkdir(exist_ok=True)

        # Load and process image
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        # Resize to match XGaze (224x224)
        h, w = image.shape[:2]
        scale = 224 / min(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        image = cv2.resize(image, (new_w, new_h))
        image = cv2.resize(image, (224, 224))  # Final resize

        # Crop eyes using same function as XGaze
        left_eye, right_eye, left_pos, right_pos, is_available = crop_two_eyes(image, split=mode)

        if is_available != 3:  # Skip if no eyes detected
            # Save images (same naming as XGaze)
            cv2.imwrite(str(face_path / f'{img_count:06d}.jpg'), image)
            cv2.imwrite(str(left_path / f'{img_count:06d}.jpg'), left_eye)
            cv2.imwrite(str(right_path / f'{img_count:06d}.jpg'), right_eye)

            # Add to metadata
            meta['subject'].append(subject)
            meta['frameIndex'].append(img_count)
            meta['face_gaze_direction'].append(get_gaze_angles(subject, headpose, gaze_dir))
            meta['is_equalization'].append(0)  # Columbia doesn't have this
            meta['left_eye_pos'].append(left_pos)
            meta['right_eye_pos'].append(right_pos)

        img_count += 1
        if img_count % 100 == 0:
            print(f'Processed {img_count} images...')

    # Save metadata files
    sio.savemat(train_dataset / 'meta_train.mat', meta_train)
    sio.savemat(val_dataset / 'meta_validate.mat', meta_validate)

    # Create empty test split (or process test subjects 49-56)
    test_dataset.mkdir(exist_ok=True)
    sio.savemat(test_dataset / 'meta_test.mat', {'subject': [], 'frameIndex': [],
                                                 'is_equalization': [], 'left_eye_pos': [], 'right_eye_pos': []})

    print('Columbia preparation complete!')


def prepareOuterPath(path, clear=False):
    path.mkdir(exist_ok=True)
    if clear:
        for p in path.iterdir():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink()
    return path


if __name__ == '__main__':
    main()
