"""
Visualization tools for understanding preprocessing and augmentation
Helps debug and validate the preprocessing pipeline
"""

import matplotlib.pyplot as plt
import numpy as np
import cv2
from pathlib import Path
import seaborn as sns


# ============================================================================
# 1. Preprocessing Visualization
# ============================================================================

class PreprocessingVisualizer:
    """Visualize preprocessing steps"""

    @staticmethod
    def visualize_preprocessing_steps(image, preprocessor):
        """
        Show each preprocessing step visually
        """
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('Preprocessing Pipeline Steps', fontsize=16)

        # Step 1: Original image
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('1. Original Image')
        axes[0, 0].axis('off')

        # Step 2: Face detection
        face_bbox = preprocessor._detect_face(image)
        img_with_face = image.copy()
        if face_bbox:
            x, y, w, h = face_bbox
            cv2.rectangle(img_with_face, (x, y), (x + w, y + h), (0, 255, 0), 3)
        axes[0, 1].imshow(cv2.cvtColor(img_with_face, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('2. Face Detection')
        axes[0, 1].axis('off')

        # Step 3: Face alignment
        if face_bbox:
            aligned_face, _ = preprocessor._align_face(image, face_bbox)
            axes[0, 2].imshow(cv2.cvtColor(aligned_face, cv2.COLOR_BGR2RGB))
            axes[0, 2].set_title('3. Face Alignment')
            axes[0, 2].axis('off')

            # Step 4: Eye detection
            left_eye, right_eye, eye_centers = preprocessor._extract_eyes(aligned_face)
            if left_eye is not None:
                axes[0, 3].imshow(cv2.cvtColor(left_eye, cv2.COLOR_BGR2RGB))
                axes[0, 3].set_title('4. Left Eye Extracted')
                axes[0, 3].axis('off')

                axes[1, 0].imshow(cv2.cvtColor(right_eye, cv2.COLOR_BGR2RGB))
                axes[1, 0].set_title('5. Right Eye Extracted')
                axes[1, 0].axis('off')

                # Step 5: Face region
                face_region = preprocessor._extract_face_region(aligned_face)
                axes[1, 1].imshow(cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB))
                axes[1, 1].set_title('6. Face Region (224x224)')
                axes[1, 1].axis('off')

                # Step 6: Face grid
                face_grid = preprocessor._create_face_grid(
                    eye_centers, aligned_face.shape
                )
                axes[1, 2].imshow(face_grid, cmap='hot')
                axes[1, 2].set_title('7. Face Grid (25x25)')
                axes[1, 2].axis('off')

                # Step 7: Quality metrics
                mean_brightness = np.mean(face_region)
                gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

                quality_text = f"Brightness: {mean_brightness:.1f}\n"
                quality_text += f"Sharpness: {laplacian_var:.1f}\n"
                quality_text += f"Quality: {'PASS' if laplacian_var > 100 else 'FAIL'}"

                axes[1, 3].text(0.1, 0.5, quality_text,
                                fontsize=12, verticalalignment='center')
                axes[1, 3].set_title('8. Quality Metrics')
                axes[1, 3].axis('off')

        plt.tight_layout()
        plt.savefig('preprocessing_steps.png', dpi=150, bbox_inches='tight')
        plt.show()

        print("Visualization saved to: preprocessing_steps.png")

    @staticmethod
    def visualize_augmentation_effects(sample, augmenter, n_augmentations=6):
        """
        Show multiple augmentations of the same sample
        """
        fig, axes = plt.subplots(4, n_augmentations + 1, figsize=(20, 12))
        fig.suptitle('Data Augmentation Examples', fontsize=16)

        # Original sample (first column)
        left_eye = cv2.imread(sample['left_eye_path'])
        right_eye = cv2.imread(sample['right_eye_path'])
        face = cv2.imread(sample['face_path'])
        face_grid = np.load(sample['grid_path'])
        gaze = np.array(sample['gaze'])

        # Show original
        axes[0, 0].imshow(cv2.cvtColor(left_eye, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')

        axes[1, 0].imshow(cv2.cvtColor(right_eye, cv2.COLOR_BGR2RGB))
        axes[1, 0].axis('off')

        axes[2, 0].imshow(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        axes[2, 0].axis('off')

        axes[3, 0].imshow(face_grid, cmap='hot')
        axes[3, 0].axis('off')
        axes[3, 0].text(0.5, -0.1, f'Gaze: ({gaze[0]:.2f}, {gaze[1]:.2f})',
                        transform=axes[3, 0].transAxes, ha='center')

        # Show augmented versions
        for i in range(n_augmentations):
            aug_left, aug_right, aug_face, aug_grid, aug_gaze = \
                augmenter.augment_sample(
                    left_eye.copy(), right_eye.copy(), face.copy(),
                    face_grid.copy(), gaze.copy()
                )

            axes[0, i + 1].imshow(aug_left)
            axes[0, i + 1].set_title(f'Aug {i + 1}')
            axes[0, i + 1].axis('off')

            axes[1, i + 1].imshow(aug_right)
            axes[1, i + 1].axis('off')

            axes[2, i + 1].imshow(aug_face)
            axes[2, i + 1].axis('off')

            axes[3, i + 1].imshow(aug_grid, cmap='hot')
            axes[3, i + 1].axis('off')
            axes[3, i + 1].text(0.5, -0.1,
                                f'Gaze: ({aug_gaze[0]:.2f}, {aug_gaze[1]:.2f})',
                                transform=axes[3, i + 1].transAxes, ha='center')

        # Add row labels
        row_labels = ['Left Eye', 'Right Eye', 'Face', 'Grid + Gaze']
        for i, label in enumerate(row_labels):
            axes[i, 0].set_ylabel(label, fontsize=12, rotation=0,
                                  labelpad=60, va='center')

        plt.tight_layout()
        plt.savefig('augmentation_examples.png', dpi=150, bbox_inches='tight')
        plt.show()

        print("Augmentation visualization saved to: augmentation_examples.png")


# ============================================================================
# 2. Dataset Statistics and Analysis
# ============================================================================

class DatasetAnalyzer:
    """Analyze preprocessed dataset statistics"""

    @staticmethod
    def analyze_dataset(metadata_path):
        """Generate comprehensive dataset statistics"""
        import json

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        samples = metadata['samples']

        print("=" * 60)
        print("Dataset Statistics")
        print("=" * 60)
        print(f"\nTotal samples: {len(samples)}")

        # Analyze gaze distribution
        gazes = np.array([s['gaze'] for s in samples])

        print(f"\nGaze Statistics:")
        print(f"  X-coordinate:")
        print(f"    Mean: {np.mean(gazes[:, 0]):.3f}")
        print(f"    Std:  {np.std(gazes[:, 0]):.3f}")
        print(f"    Range: [{np.min(gazes[:, 0]):.3f}, {np.max(gazes[:, 0]):.3f}]")

        print(f"  Y-coordinate:")
        print(f"    Mean: {np.mean(gazes[:, 1]):.3f}")
        print(f"    Std:  {np.std(gazes[:, 1]):.3f}")
        print(f"    Range: [{np.min(gazes[:, 1]):.3f}, {np.max(gazes[:, 1]):.3f}]")

        # Person distribution
        person_ids = [s['person_id'] for s in samples]
        unique_persons = set(person_ids)
        print(f"\nNumber of unique persons: {len(unique_persons)}")

        # Samples per person
        from collections import Counter
        person_counts = Counter(person_ids)
        print(f"Samples per person:")
        print(f"  Min: {min(person_counts.values())}")
        print(f"  Max: {max(person_counts.values())}")
        print(f"  Mean: {np.mean(list(person_counts.values())):.1f}")

        # Visualize distributions
        DatasetAnalyzer._plot_distributions(gazes, person_counts)

    @staticmethod
    def _plot_distributions(gazes, person_counts):
        """Plot gaze and person distributions"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Gaze X distribution
        axes[0, 0].hist(gazes[:, 0], bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].set_title('Gaze X-coordinate Distribution')
        axes[0, 0].set_xlabel('X coordinate')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(alpha=0.3)

        # Gaze Y distribution
        axes[0, 1].hist(gazes[:, 1], bins=50, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].set_title('Gaze Y-coordinate Distribution')
        axes[0, 1].set_xlabel('Y coordinate')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(alpha=0.3)

        # 2D Gaze distribution (heatmap)
        axes[1, 0].scatter(gazes[:, 0], gazes[:, 1], alpha=0.1, s=1)
        axes[1, 0].set_title('2D Gaze Distribution')
        axes[1, 0].set_xlabel('X coordinate')
        axes[1, 0].set_ylabel('Y coordinate')
        axes[1, 0].grid(alpha=0.3)

        # Samples per person
        person_ids = list(person_counts.keys())
        counts = list(person_counts.values())
        axes[1, 1].bar(range(len(person_ids)), counts, alpha=0.7, color='purple')
        axes[1, 1].set_title('Samples per Person')
        axes[1, 1].set_xlabel('Person ID')
        axes[1, 1].set_ylabel('Number of samples')
        axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('dataset_statistics.png', dpi=150, bbox_inches='tight')
        plt.show()

        print("\nStatistics visualization saved to: dataset_statistics.png")


# ============================================================================
# 3. Quality Assurance
# ============================================================================

class QualityAssurance:
    """Quality checks for preprocessed data"""

    @staticmethod
    def check_data_quality(metadata_path, sample_size=100):
        """
        Perform quality checks on random samples
        """
        import json
        import random

        with open(metadata_path, 'r') as f:
            metadata = json.load(f)

        samples = metadata['samples']
        check_samples = random.sample(samples, min(sample_size, len(samples)))

        print("=" * 60)
        print("Quality Assurance Report")
        print("=" * 60)

        issues = {
            'missing_files': [],
            'corrupt_images': [],
            'low_brightness': [],
            'low_sharpness': [],
            'invalid_gaze': []
        }

        for i, sample in enumerate(check_samples):
            if i % 20 == 0:
                print(f"Checking sample {i}/{len(check_samples)}...")

            # Check file existence
            for key in ['left_eye_path', 'right_eye_path', 'face_path', 'grid_path']:
                if not Path(sample[key]).exists():
                    issues['missing_files'].append(sample['sample_id'])
                    continue

            try:
                # Check images
                left_eye = cv2.imread(sample['left_eye_path'])
                right_eye = cv2.imread(sample['right_eye_path'])
                face = cv2.imread(sample['face_path'])

                if left_eye is None or right_eye is None or face is None:
                    issues['corrupt_images'].append(sample['sample_id'])
                    continue

                # Check brightness
                for img, name in [(left_eye, 'left'), (right_eye, 'right'), (face, 'face')]:
                    brightness = np.mean(img)
                    if brightness < 20 or brightness > 235:
                        issues['low_brightness'].append(
                            f"{sample['sample_id']}_{name}"
                        )

                # Check sharpness
                gray_face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                sharpness = cv2.Laplacian(gray_face, cv2.CV_64F).var()
                if sharpness < 100:
                    issues['low_sharpness'].append(sample['sample_id'])

                # Check gaze validity
                gaze = np.array(sample['gaze'])
                if np.any(np.isnan(gaze)) or np.any(np.isinf(gaze)):
                    issues['invalid_gaze'].append(sample['sample_id'])

            except Exception as e:
                print(f"Error checking {sample['sample_id']}: {e}")

        # Print report
        print("\nQuality Check Results:")
        print("-" * 60)

        total_issues = sum(len(v) for v in issues.values())

        if total_issues == 0:
            print("✓ All checks passed! Dataset quality is good.")
        else:
            print(f"⚠ Found {total_issues} issues:")
            for issue_type, issue_samples in issues.items():
                if issue_samples:
                    print(f"  - {issue_type}: {len(issue_samples)} samples")
                    if len(issue_samples) <= 5:
                        for s in issue_samples:
                            print(f"      {s}")
                    else:
                        print(f"      (showing first 5)")
                        for s in issue_samples[:5]:
                            print(f"      {s}")

        return issues


# ============================================================================
# 4. Interactive Data Explorer
# ============================================================================

def explore_preprocessed_data(metadata_path, n_samples=5):
    """
    Interactive exploration of preprocessed data
    """
    import json
    import random

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    samples = random.sample(metadata['samples'], n_samples)

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle('Random Sample Explorer', fontsize=16)

    for i, sample in enumerate(samples):
        # Load data
        left_eye = cv2.imread(sample['left_eye_path'])
        right_eye = cv2.imread(sample['right_eye_path'])
        face = cv2.imread(sample['face_path'])
        face_grid = np.load(sample['grid_path'])
        gaze = sample['gaze']

        # Display
        axes[i, 0].imshow(cv2.cvtColor(left_eye, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title(f"Sample {i + 1}: Left Eye")
        axes[i, 0].axis('off')

        axes[i, 1].imshow(cv2.cvtColor(right_eye, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title("Right Eye")
        axes[i, 1].axis('off')

        axes[i, 2].imshow(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        axes[i, 2].set_title("Face")
        axes[i, 2].axis('off')

        axes[i, 3].imshow(face_grid, cmap='hot')
        axes[i, 3].set_title("Face Grid")
        axes[i, 3].axis('off')

        # Add gaze info
        axes[i, 0].text(0.5, -0.15,
                        f"Gaze: ({gaze[0]:.3f}, {gaze[1]:.3f})\n"
                        f"Person: {sample['person_id']}",
                        transform=axes[i, 0].transAxes,
                        ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('data_explorer.png', dpi=150, bbox_inches='tight')
    plt.show()

    print("Data explorer visualization saved to: data_explorer.png")


# ============================================================================
# 5. Main Usage
# ============================================================================

if __name__ == '__main__':
    print("""
    Data Preprocessing Visualization Tools
    ======================================

    This script provides tools to visualize and validate your preprocessing:

    1. Preprocessing steps visualization
    2. Augmentation effects visualization
    3. Dataset statistics analysis
    4. Quality assurance checks
    5. Interactive data exploration
    """)

    # Example usage
    # preprocessor = MPIIGazePreprocessor('./MPIIGaze_raw', './MPIIGaze_processed')
    # PreprocessingVisualizer.visualize_preprocessing_steps(sample_image, preprocessor)

    # DatasetAnalyzer.analyze_dataset('./MPIIGaze_processed/train_metadata.json')

    # QualityAssurance.check_data_quality('./MPIIGaze_processed/train_metadata.json')

    # explore_preprocessed_data('./MPIIGaze_processed/train_metadata.json', n_samples=5)