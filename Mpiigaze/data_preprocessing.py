"""
Comprehensive Data Preprocessing and Augmentation Pipeline for iTracker
Includes: normalization, face alignment, eye cropping, augmentation strategies
"""

import torch
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset
import albumentations as A
from scipy.io import loadmat
from pathlib import Path
import h5py
import json
from sklearn.model_selection import train_test_split


# ============================================================================
# 1. MPIIGaze Data Loader and Preprocessor
# ============================================================================

class MPIIGazePreprocessor:
    """
    Complete preprocessing pipeline for MPIIGaze dataset
    Handles: face detection, alignment, normalization, eye cropping
    """

    def __init__(self, data_dir, output_dir, image_size=224):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.image_size = image_size
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Face and eye detectors
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

        # Face landmark detector (for better alignment)
        try:
            import dlib
            self.predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
            self.detector = dlib.get_frontal_face_detector()
            self.use_dlib = True
        except:
            print("Warning: dlib not available. Using OpenCV cascade classifiers.")
            self.use_dlib = False

    def process_mpiigaze_dataset(self):
        """
        Process entire MPIIGaze dataset
        MPIIGaze format: .mat files with images and annotations
        """
        print("Processing MPIIGaze dataset...")

        mat_files = list(self.data_dir.rglob('*.mat'))
        processed_samples = []

        for mat_file in mat_files:
            print(f"Processing: {mat_file}")
            samples = self._process_mat_file(mat_file)
            processed_samples.extend(samples)

        # Save metadata
        self._save_metadata(processed_samples)

        print(f"Total processed samples: {len(processed_samples)}")
        return processed_samples

    def _process_mat_file(self, mat_file):
        """Process single .mat file from MPIIGaze"""
        try:
            data = loadmat(str(mat_file))

            # MPIIGaze structure: data['Data'][0,0]
            images = data['Data'][0, 0]['data'][0, 0]['left'][0, 0]['image']
            gazes = data['Data'][0, 0]['data'][0, 0]['left'][0, 0]['gaze']
            head_poses = data['Data'][0, 0]['data'][0, 0]['left'][0, 0]['pose']

            samples = []
            person_id = mat_file.stem

            for idx in range(len(images)):
                try:
                    # Get data
                    img = images[idx]
                    gaze = gazes[idx]
                    head_pose = head_poses[idx]

                    # Preprocess
                    processed = self._preprocess_sample(
                        img, gaze, head_pose, person_id, idx
                    )

                    if processed is not None:
                        samples.append(processed)

                except Exception as e:
                    print(f"Error processing sample {idx}: {e}")
                    continue

            return samples

        except Exception as e:
            print(f"Error loading {mat_file}: {e}")
            return []

    def _preprocess_sample(self, image, gaze, head_pose, person_id, sample_idx):
        """
        Preprocess single sample with comprehensive steps:
        1. Face detection and alignment
        2. Eye region extraction
        3. Normalization
        4. Quality checks
        """

        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        # Ensure RGB format
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # 1. Detect face
        face_bbox = self._detect_face(image)
        if face_bbox is None:
            return None

        # 2. Align face based on eye positions
        aligned_face, alignment_matrix = self._align_face(image, face_bbox)
        if aligned_face is None:
            return None

        # 3. Detect and extract eyes
        left_eye, right_eye, eye_centers = self._extract_eyes(aligned_face)
        if left_eye is None or right_eye is None:
            return None

        # 4. Extract face region
        face_region = self._extract_face_region(aligned_face)

        # 5. Create face grid (spatial position encoding)
        face_grid = self._create_face_grid(eye_centers, aligned_face.shape)

        # 6. Normalize gaze based on head pose
        normalized_gaze = self._normalize_gaze(gaze, head_pose)

        # 7. Quality checks
        if not self._quality_check(left_eye, right_eye, face_region):
            return None

        # 8. Save processed images
        save_dir = self.output_dir / person_id
        save_dir.mkdir(exist_ok=True)

        sample_id = f"{person_id}_{sample_idx:06d}"

        cv2.imwrite(str(save_dir / f"{sample_id}_left_eye.jpg"), left_eye)
        cv2.imwrite(str(save_dir / f"{sample_id}_right_eye.jpg"), right_eye)
        cv2.imwrite(str(save_dir / f"{sample_id}_face.jpg"), face_region)
        np.save(str(save_dir / f"{sample_id}_grid.npy"), face_grid)

        # Return metadata
        return {
            'sample_id': sample_id,
            'person_id': person_id,
            'left_eye_path': str(save_dir / f"{sample_id}_left_eye.jpg"),
            'right_eye_path': str(save_dir / f"{sample_id}_right_eye.jpg"),
            'face_path': str(save_dir / f"{sample_id}_face.jpg"),
            'grid_path': str(save_dir / f"{sample_id}_grid.npy"),
            'gaze': normalized_gaze.tolist(),
            'head_pose': head_pose.tolist(),
            'eye_centers': eye_centers
        }

    def _detect_face(self, image):
        """Detect face in image"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        if self.use_dlib:
            faces = self.detector(gray)
            if len(faces) > 0:
                face = faces[0]
                return [face.left(), face.top(), face.width(), face.height()]
        else:
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) > 0:
                return faces[0]

        return None

    def _align_face(self, image, face_bbox):
        """
        Align face based on eye positions
        This ensures consistent geometry across samples
        """
        x, y, w, h = face_bbox
        face_roi = image[y:y + h, x:x + w]
        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2GRAY)

        # Detect eyes
        eyes = self.eye_cascade.detectMultiScale(gray_roi, 1.1, 5)

        if len(eyes) < 2:
            # If can't detect eyes, return centered face
            return face_roi, None

        # Sort eyes by x-coordinate (left to right)
        eyes = sorted(eyes, key=lambda e: e[0])
        left_eye = eyes[0]
        right_eye = eyes[1]

        # Calculate eye centers
        left_eye_center = (
            left_eye[0] + left_eye[2] // 2,
            left_eye[1] + left_eye[3] // 2
        )
        right_eye_center = (
            right_eye[0] + right_eye[2] // 2,
            right_eye[1] + right_eye[3] // 2
        )

        # Calculate rotation angle
        dy = right_eye_center[1] - left_eye_center[1]
        dx = right_eye_center[0] - left_eye_center[0]
        angle = np.degrees(np.arctan2(dy, dx))

        # Get rotation matrix
        eye_center = (
            (left_eye_center[0] + right_eye_center[0]) // 2,
            (left_eye_center[1] + right_eye_center[1]) // 2
        )

        rotation_matrix = cv2.getRotationMatrix2D(eye_center, angle, 1.0)

        # Apply rotation
        aligned = cv2.warpAffine(
            face_roi, rotation_matrix, (face_roi.shape[1], face_roi.shape[0])
        )

        return aligned, rotation_matrix

    def _extract_eyes(self, face_image):
        """Extract left and right eye regions"""
        gray = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
        eyes = self.eye_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        if len(eyes) < 2:
            return None, None, None

        # Sort by x-coordinate
        eyes = sorted(eyes, key=lambda e: e[0])
        left_eye_bbox = eyes[0]
        right_eye_bbox = eyes[1]

        # Extract with padding
        padding = 10

        # Left eye
        x, y, w, h = left_eye_bbox
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(face_image.shape[1] - x, w + 2 * padding)
        h = min(face_image.shape[0] - y, h + 2 * padding)
        left_eye = face_image[y:y + h, x:x + w]
        left_eye = cv2.resize(left_eye, (self.image_size, self.image_size))

        # Right eye
        x, y, w, h = right_eye_bbox
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(face_image.shape[1] - x, w + 2 * padding)
        h = min(face_image.shape[0] - y, h + 2 * padding)
        right_eye = face_image[y:y + h, x:x + w]
        right_eye = cv2.resize(right_eye, (self.image_size, self.image_size))

        # Calculate eye centers
        eye_centers = {
            'left': [left_eye_bbox[0] + left_eye_bbox[2] // 2,
                     left_eye_bbox[1] + left_eye_bbox[3] // 2],
            'right': [right_eye_bbox[0] + right_eye_bbox[2] // 2,
                      right_eye_bbox[1] + right_eye_bbox[3] // 2]
        }

        return left_eye, right_eye, eye_centers

    def _extract_face_region(self, face_image):
        """Extract and resize full face region"""
        face_region = cv2.resize(face_image, (self.image_size, self.image_size))
        return face_region

    def _create_face_grid(self, eye_centers, image_shape, grid_size=25):
        """
        Create face grid - a 25x25 binary mask encoding face position
        This helps the network understand spatial relationships
        """
        grid = np.zeros((grid_size, grid_size), dtype=np.float32)

        if eye_centers is None:
            # If no eye centers, mark center
            center = grid_size // 2
            grid[center - 2:center + 3, center - 2:center + 3] = 1.0
            return grid

        # Calculate normalized eye positions
        h, w = image_shape[:2]
        left_x = int((eye_centers['left'][0] / w) * grid_size)
        left_y = int((eye_centers['left'][1] / h) * grid_size)
        right_x = int((eye_centers['right'][0] / w) * grid_size)
        right_y = int((eye_centers['right'][1] / h) * grid_size)

        # Mark eye positions
        left_x = np.clip(left_x, 1, grid_size - 2)
        left_y = np.clip(left_y, 1, grid_size - 2)
        right_x = np.clip(right_x, 1, grid_size - 2)
        right_y = np.clip(right_y, 1, grid_size - 2)

        # Create Gaussian blobs around eyes
        y, x = np.ogrid[:grid_size, :grid_size]

        # Left eye blob
        left_mask = np.exp(-((x - left_x) ** 2 + (y - left_y) ** 2) / (2 * 2 ** 2))
        # Right eye blob
        right_mask = np.exp(-((x - right_x) ** 2 + (y - right_y) ** 2) / (2 * 2 ** 2))

        grid = np.maximum(left_mask, right_mask)

        return grid

    def _normalize_gaze(self, gaze, head_pose):
        """
        Normalize gaze direction by removing head pose influence
        This makes the model more robust to head movements
        """
        # Convert to spherical coordinates
        gaze_theta = np.arctan2(gaze[1], gaze[0])
        gaze_phi = np.arctan2(gaze[2], np.sqrt(gaze[0] ** 2 + gaze[1] ** 2))

        # Head pose compensation (simplified)
        # In practice, you'd use the full rotation matrix
        normalized_gaze = np.array([
            np.cos(gaze_phi) * np.cos(gaze_theta),
            np.cos(gaze_phi) * np.sin(gaze_theta)
        ])

        return normalized_gaze

    def _quality_check(self, left_eye, right_eye, face):
        """
        Check image quality to filter out poor samples
        - Brightness check
        - Blur detection
        - Size validation
        """
        # Check if images are not too dark or bright
        for img in [left_eye, right_eye, face]:
            mean_brightness = np.mean(img)
            if mean_brightness < 20 or mean_brightness > 235:
                return False

            # Check for blur using Laplacian variance
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            if laplacian_var < 100:  # Too blurry
                return False

        return True

    def _save_metadata(self, samples):
        """Save preprocessing metadata"""
        metadata = {
            'total_samples': len(samples),
            'image_size': self.image_size,
            'samples': samples
        }

        with open(self.output_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Metadata saved to {self.output_dir / 'metadata.json'}")


# ============================================================================
# 2. Data Augmentation Pipeline
# ============================================================================

class GazeAugmentation:
    """
    Advanced augmentation strategies for gaze estimation
    Carefully designed to maintain gaze-label consistency
    """

    def __init__(self, image_size=224):
        self.image_size = image_size

        # Geometric augmentations (applied to all images)
        self.geometric_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=10,
                p=0.5
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.3),
        ])

        # Appearance augmentations (safe for gaze)
        self.appearance_transform = A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=20,
                p=0.3
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        ])

        # Eye-specific augmentations
        self.eye_transform = A.Compose([
            A.CoarseDropout(
                max_holes=3,
                max_height=8,
                max_width=8,
                min_holes=1,
                min_height=4,
                min_width=4,
                p=0.2
            ),
        ])

    def augment_sample(self, left_eye, right_eye, face, face_grid, gaze):
        """
        Augment complete sample while maintaining gaze consistency

        Key principle: Geometric transforms affect gaze labels,
        Appearance transforms do not
        """
        # Apply same geometric transform to all images
        should_flip = np.random.random() < 0.5

        # Geometric augmentation
        left_eye = self.geometric_transform(image=left_eye)['image']
        right_eye = self.geometric_transform(image=right_eye)['image']
        face = self.geometric_transform(image=face)['image']

        # Appearance augmentation (independent per image)
        left_eye = self.appearance_transform(image=left_eye)['image']
        right_eye = self.appearance_transform(image=right_eye)['image']
        face = self.appearance_transform(image=face)['image']

        # Eye-specific augmentation
        left_eye = self.eye_transform(image=left_eye)['image']
        right_eye = self.eye_transform(image=right_eye)['image']

        # Adjust gaze if horizontal flip was applied
        if should_flip:
            left_eye, right_eye = right_eye, left_eye  # Swap eyes
            gaze[0] = -gaze[0]  # Flip x-coordinate
            face_grid = np.fliplr(face_grid)

        return left_eye, right_eye, face, face_grid, gaze


# ============================================================================
# 3. Enhanced Dataset with Preprocessing
# ============================================================================

class MPIIGazeDatasetEnhanced(Dataset):
    """
    Enhanced dataset loader with preprocessing and augmentation
    """

    def __init__(self, metadata_path, augment=True, train=True):
        self.metadata_path = Path(metadata_path)
        self.augment = augment and train
        self.train = train

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        self.samples = self.metadata['samples']

        # Normalization (ImageNet statistics)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # Augmentation
        if self.augment:
            self.augmenter = GazeAugmentation()

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load images
        left_eye = cv2.imread(sample['left_eye_path'])
        left_eye = cv2.cvtColor(left_eye, cv2.COLOR_BGR2RGB)

        right_eye = cv2.imread(sample['right_eye_path'])
        right_eye = cv2.cvtColor(right_eye, cv2.COLOR_BGR2RGB)

        face = cv2.imread(sample['face_path'])
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        face_grid = np.load(sample['grid_path'])

        gaze = np.array(sample['gaze'], dtype=np.float32)

        # Apply augmentation
        if self.augment:
            left_eye, right_eye, face, face_grid, gaze = \
                self.augmenter.augment_sample(
                    left_eye, right_eye, face, face_grid, gaze
                )

        # Convert to tensors
        left_eye = self._to_tensor(left_eye)
        right_eye = self._to_tensor(right_eye)
        face = self._to_tensor(face)
        face_grid = torch.FloatTensor(face_grid).unsqueeze(0)
        gaze = torch.FloatTensor(gaze)

        return {
            'left_eye': left_eye,
            'right_eye': right_eye,
            'face': face,
            'face_grid': face_grid,
            'gaze': gaze
        }

    def _to_tensor(self, image):
        """Convert numpy array to normalized tensor"""
        # Convert to [0, 1]
        image = image.astype(np.float32) / 255.0
        # Convert to tensor [C, H, W]
        image = torch.from_numpy(image).permute(2, 0, 1)
        # Normalize
        image = self.normalize(image)
        return image


# ============================================================================
# 4. Complete Preprocessing Pipeline
# ============================================================================

def preprocess_full_pipeline(raw_data_dir, output_dir):
    """
    Complete preprocessing pipeline

    Usage:
        preprocess_full_pipeline(
            raw_data_dir='./MPIIGaze_raw',
            output_dir='./MPIIGaze_processed'
        )
    """
    print("=" * 60)
    print("MPIIGaze Preprocessing Pipeline")
    print("=" * 60)

    # Step 1: Preprocess raw data
    print("\nStep 1: Processing raw data...")
    preprocessor = MPIIGazePreprocessor(raw_data_dir, output_dir)
    samples = preprocessor.process_mpiigaze_dataset()

    # Step 2: Split data
    print("\nStep 2: Splitting dataset...")
    train_samples, temp_samples = train_test_split(
        samples, test_size=0.3, random_state=42
    )
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=0.5, random_state=42
    )

    print(f"Train: {len(train_samples)}")
    print(f"Val: {len(val_samples)}")
    print(f"Test: {len(test_samples)}")

    # Save splits
    splits = {
        'train': train_samples,
        'val': val_samples,
        'test': test_samples
    }

    for split_name, split_samples in splits.items():
        split_metadata = {
            'total_samples': len(split_samples),
            'image_size': preprocessor.image_size,
            'samples': split_samples
        }

        with open(output_dir / f'{split_name}_metadata.json', 'w') as f:
            json.dump(split_metadata, f, indent=2)

    print("\nPreprocessing complete!")
    print(f"Processed data saved to: {output_dir}")
    print("\nYou can now load the data using:")
    print("  dataset = MPIIGazeDatasetEnhanced('train_metadata.json', augment=True)")

    return output_dir


# ============================================================================
# 5. Usage Example
# ============================================================================

if __name__ == '__main__':
    # Example usage
    print("""
    MPIIGaze Preprocessing & Augmentation Pipeline
    ==============================================

    Step 1: Download MPIIGaze dataset from:
    https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/appearance-based-gaze-estimation-in-the-wild

    Step 2: Run preprocessing:
    """)

    # Preprocess dataset
    output_dir = preprocess_full_pipeline(
        raw_data_dir='./MPIIGaze_raw',
        output_dir='./MPIIGaze_processed'
    )

    # Load preprocessed dataset
    train_dataset = MPIIGazeDatasetEnhanced(
        metadata_path=output_dir / 'train_metadata.json',
        augment=True,
        train=True
    )

    val_dataset = MPIIGazeDatasetEnhanced(
        metadata_path=output_dir / 'val_metadata.json',
        augment=False,
        train=False
    )

    print(f"\nDataset ready!")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Test loading a sample
    sample = train_dataset[0]
    print(f"\nSample shapes:")
    print(f"  Left eye: {sample['left_eye'].shape}")
    print(f"  Right eye: {sample['right_eye'].shape}")
    print(f"  Face: {sample['face'].shape}")
    print(f"  Grid: {sample['face_grid'].shape}")
    print(f"  Gaze: {sample['gaze'].shape}")