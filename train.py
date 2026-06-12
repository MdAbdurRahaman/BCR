import os
# Allow local filesystem backend for MLflow tracking (MLflow 3.x compatibility)
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import sys
import zipfile
import logging
import argparse
import random
import json
import time
from typing import Tuple, Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import mlflow
import mlflow.keras

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

# Fix random seeds for reproducibility
def fix_seeds(seed: int = 42) -> None:
    """Fix random seeds for NumPy, Python random, and TensorFlow."""
    logging.info(f"Fixing random seeds to {seed} for reproducibility.")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'

# Dataset Downloading & Fallback
def download_dataset(dataset_dir: str = "data") -> str:
    """
    Downloads BanglaLekha-Isolated dataset from Mendeley Data.
    If download fails or times out, falls back to generating a synthetic dataset.
    """
    os.makedirs(dataset_dir, exist_ok=True)
    zip_path = os.path.join(dataset_dir, "BanglaLekha-Isolated.zip")
    extracted_dir = os.path.join(dataset_dir, "BanglaLekha-Isolated")

    if os.path.exists(extracted_dir) and len(os.listdir(extracted_dir)) >= 84:
        logging.info(f"Dataset already extracted at {extracted_dir}")
        return extracted_dir

    url = "https://data.mendeley.com/datasets/hf6sf8zrkc/2/files/84a28249-1663-448f-8d9b-81977e997576/BanglaLekha-Isolated.zip"
    logging.info(f"Attempting to download dataset from: {url}")
    
    import urllib.request
    try:
        # Request with a timeout
        start_time = time.time()
        urllib.request.urlretrieve(url, zip_path)
        logging.info(f"Download complete in {time.time() - start_time:.2f} seconds.")
        
        logging.info("Extracting ZIP file...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dataset_dir)
        
        # Cleanup zip
        if os.path.exists(zip_path):
            os.remove(zip_path)
            
        logging.info(f"Dataset extracted to {extracted_dir}")
        return extracted_dir
    except Exception as e:
        logging.error(f"Download failed: {e}. Falling back to generating a synthetic handwritten-like dataset.")
        return generate_synthetic_dataset(dataset_dir)

def generate_synthetic_dataset(dataset_dir: str) -> str:
    """
    Generates a synthetic handwritten-like dataset of 84 classes of Bangla-style shapes
    to ensure the training script runs out-of-the-box in offline/constrained environments.
    """
    extracted_dir = os.path.join(dataset_dir, "BanglaLekha-Isolated")
    os.makedirs(extracted_dir, exist_ok=True)
    
    logging.info("Generating synthetic dataset (84 classes)...")
    
    # 84 classes
    num_classes = 84
    samples_per_class = 20  # Fast generation
    
    for c in range(1, num_classes + 1):
        class_folder = os.path.join(extracted_dir, str(c))
        os.makedirs(class_folder, exist_ok=True)
        
        for s in range(samples_per_class):
            # Create a black background
            img = np.zeros((64, 64), dtype=np.uint8)
            
            # Draw distinctive patterns based on class index using OpenCV to avoid Font issues
            # We seed the pattern by class so that they are highly distinct and the model can learn them!
            np.random.seed(c * 100 + s)
            
            # Draw class-specific geometric shapes
            num_shapes = (c % 4) + 1
            for _ in range(num_shapes):
                color = int(np.random.randint(180, 255))
                thickness = int(np.random.randint(2, 5))
                
                shape_type = c % 3
                if shape_type == 0:
                    # Draw circle/ellipse
                    center = (int(np.random.randint(20, 44)), int(np.random.randint(20, 44)))
                    axes = (int(np.random.randint(10, 20)), int(np.random.randint(10, 20)))
                    import cv2
                    cv2.ellipse(img, center, axes, np.random.randint(0, 360), 0, 360, color, thickness)
                elif shape_type == 1:
                    # Draw a couple of lines
                    pt1 = (int(np.random.randint(5, 30)), int(np.random.randint(5, 59)))
                    pt2 = (int(np.random.randint(30, 59)), int(np.random.randint(5, 59)))
                    import cv2
                    cv2.line(img, pt1, pt2, color, thickness)
                else:
                    # Draw polygon/curves
                    pts = np.array([
                        [np.random.randint(5, 30), np.random.randint(5, 30)],
                        [np.random.randint(30, 59), np.random.randint(5, 30)],
                        [np.random.randint(20, 45), np.random.randint(30, 59)]
                    ], np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    import cv2
                    cv2.polylines(img, [pts], True, color, thickness)
            
            # Add mild gaussian noise
            noise = np.random.normal(0, 5, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            
            # Save
            img_path = os.path.join(class_folder, f"syn_{c}_{s}.png")
            Image.fromarray(img).save(img_path)
            
    logging.info(f"Synthetic dataset generated successfully at {extracted_dir}")
    return extracted_dir

# Preprocessing Functions
def preprocess_image(image_path: str, target_size: Tuple[int, int] = (64, 64)) -> np.ndarray:
    """
    Robust image preprocessing:
    1. Read image
    2. Convert to grayscale (if not already)
    3. Noise reduction (Gaussian Blur)
    4. Contrast enhancement (CLAHE)
    5. Normalization
    6. Resize to target shape
    """
    import cv2
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Fallback empty image
        return np.zeros(target_size, dtype=np.float32)
    
    # 1. Noise reduction
    img_blur = cv2.GaussianBlur(img, (5, 5), 1.0)
    
    # 2. Contrast enhancement using CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_blur)
    
    # 3. Resize
    img_resized = cv2.resize(img_clahe, target_size, interpolation=cv2.INTER_AREA)
    
    # 4. Normalization (to scale 0-1)
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    return img_normalized

def load_dataset_paths(dataset_path: str, is_demo: bool = False, max_samples: int = 80) -> Tuple[List[str], List[int]]:
    """Loads all image file paths and labels without reading the images into memory."""
    logging.info("Loading dataset paths...")
    image_paths = []
    labels = []
    
    # Sort folders to ensure consistent ordering
    folders = sorted([f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))], key=int)
    
    # In demo mode, only load a small subset of classes and samples to run instantly
    if is_demo:
        logging.info("DEMO MODE: Loading subset of classes (first 10 classes, 30 samples each).")
        folders = folders[:10]
        actual_max_samples = 30
    else:
        actual_max_samples = max_samples
        
    for folder in folders:
        class_idx = int(folder) - 1 # 0-indexed for model
        folder_path = os.path.join(dataset_path, folder)
        image_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if len(image_files) > actual_max_samples:
            # Shuffle and take a subset of image files
            random.shuffle(image_files)
            image_files = image_files[:actual_max_samples]
            
        for img_path in image_files:
            image_paths.append(img_path)
            labels.append(class_idx)
            
    logging.info(f"Loaded {len(image_paths)} image paths belonging to {len(np.unique(labels))} classes.")
    return image_paths, labels

def tf_preprocess_image(image_path_tensor, label):
    """tf.data map function to read and preprocess image on-the-fly."""
    def _preprocess(img_path_bytes):
        img_path = img_path_bytes.numpy().decode('utf-8')
        img_processed = preprocess_image(img_path)
        if img_processed is None or img_processed.size == 0:
            img_processed = np.zeros((64, 64), dtype=np.float32)
        return img_processed.astype(np.float32)
        
    [img_tensor] = tf.py_function(_preprocess, [image_path_tensor], [tf.float32])
    img_tensor.set_shape((64, 64))
    img_tensor = tf.expand_dims(img_tensor, axis=-1)
    return img_tensor, label

# Model Definitions
def create_custom_cnn(input_shape: Tuple[int, int, int], num_classes: int) -> keras.Model:
    """Builds a Custom CNN architecture with data augmentation layers."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        # Fast real-time data augmentation on CPU
        layers.RandomRotation(0.1, fill_mode='constant', fill_value=0.0),
        layers.RandomTranslation(0.1, 0.1, fill_mode='constant', fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode='constant', fill_value=0.0),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="Custom_CNN")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    return model

def create_mobilenet_v2(input_shape: Tuple[int, int, int], num_classes: int) -> keras.Model:
    """Builds a Transfer Learning model using MobileNetV2."""
    # MobileNetV2 expects 3 channels, input shape is (H, W, 3)
    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False
        logging.info("Loaded MobileNetV2 with pre-trained ImageNet weights.")
    except Exception as e:
        logging.warning(f"Could not load pre-trained weights ({e}). Initializing MobileNetV2 with random weights.")
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None
        )
        base_model.trainable = False
        
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax')
    ], name="MobileNetV2_Transfer")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    return model

def plot_and_save_artifacts(y_true: np.ndarray, y_pred: np.ndarray, run_name: str, labels_dict: Dict[int, str]) -> Tuple[str, str]:
    """Generates and saves a confusion matrix plot and classification report."""
    os.makedirs("artifacts", exist_ok=True)
    
    # 1. Classification report
    unique_labels = sorted(list(set(y_true) | set(y_pred)))
    target_names = [labels_dict.get(l, str(l)) for l in unique_labels]
    
    report_str = classification_report(y_true, y_pred, labels=unique_labels, target_names=target_names)
    report_file = f"artifacts/{run_name}_classification_report.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_str)
        
    # 2. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {run_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plot_file = f"artifacts/{run_name}_confusion_matrix.png"
    plt.savefig(plot_file)
    plt.close()
    
    return report_file, plot_file

# Main Training Pipeline
def main() -> None:
    parser = argparse.ArgumentParser(description="Bangla OCR Training Script")
    parser.add_argument("--demo", action="store_true", help="Run in fast demo mode (synthetic dataset, small epochs, subset of classes)")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--max_samples", type=int, default=300, help="Maximum samples per class to load from real dataset")
    parser.add_argument("--early_stopping_patience", type=int, default=10, help="Patience for early stopping callback")
    args = parser.parse_args()
    
    fix_seeds(42)
    
    # 1. Load labels.json mapping
    labels_file = "labels.json"
    if not os.path.exists(labels_file):
        logging.error("labels.json not found in the workspace directory. Please ensure it is present.")
        sys.exit(1)
        
    with open(labels_file, 'r', encoding='utf-8') as f:
        labels_raw = json.load(f)
    # Map index string to Bengali Unicode representation
    labels_dict = {int(k): v for k, v in labels_raw.items()}
    
    # 2. Download and prepare data
    dataset_path = download_dataset("data")
    
    # 3. Load dataset paths
    image_paths, labels = load_dataset_paths(dataset_path, is_demo=args.demo, max_samples=args.max_samples)
    
    # Map class labels to continuous range [0, num_classes-1] if classes were subsetted
    unique_classes = np.unique(labels)
    num_classes = len(unique_classes)
    logging.info(f"Number of unique classes in this training session: {num_classes}")
    
    # If classes are subsetted, we need a local mapper to translate labels to standard categories
    class_idx_map = {orig_class: idx for idx, orig_class in enumerate(unique_classes)}
    y_mapped = np.array([class_idx_map[val] for val in labels], dtype=np.int32)
    
    # Create inverse mapping: model output index (0 to num_classes-1) -> original class index (0 to 83)
    model_to_class_map = {idx: int(orig_class) for idx, orig_class in enumerate(unique_classes)}
    
    # Split paths and labels (80/10/10)
    paths_train, paths_temp, y_train, y_temp = train_test_split(image_paths, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped)
    paths_val, paths_test, y_val, y_test = train_test_split(paths_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    # Convert labels to categorical
    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat = to_categorical(y_val, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)
    
    # Set up MLflow tracking with SQLite backend to prevent Windows folder spaces bugs
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Bangla_Handwritten_OCR")
    
    best_val_acc = -1.0
    best_model_name = ""
    
    epochs = 2 if args.demo else args.epochs
    batch_size = args.batch_size
    
    # Create baseline tf.data Datasets
    train_ds = tf.data.Dataset.from_tensor_slices((paths_train, y_train_cat))
    val_ds = tf.data.Dataset.from_tensor_slices((paths_val, y_val_cat))
    test_ds = tf.data.Dataset.from_tensor_slices((paths_test, y_test_cat))
    
    # Map preprocessing
    train_ds = train_ds.map(tf_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(tf_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.map(tf_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # List of experiments to run
    experiments = [
        {"name": "Custom_CNN", "input_channels": 1},
        {"name": "MobileNetV2", "input_channels": 3}
    ]
    
    for exp in experiments:
        logging.info(f"=== Starting Experiment: {exp['name']} ===")
        
        # Clear Keras backend session and collect garbage to prevent CPU OOM
        keras.backend.clear_session()
        import gc
        gc.collect()
        
        with mlflow.start_run(run_name=exp["name"]):
            # Log params
            lr_param = 5e-4 if exp["name"] == "Custom_CNN" else 1e-3
            mlflow.log_param("model_type", exp["name"])
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("batch_size", batch_size)
            mlflow.log_param("num_classes", num_classes)
            mlflow.log_param("optimizer", "Adam")
            mlflow.log_param("learning_rate", lr_param)
            
            # Prepare inputs with tf.data.Dataset mapping
            if exp["input_channels"] == 3:
                train_ds_run = train_ds.map(lambda x, y: (tf.repeat(x, 3, axis=-1), y), num_parallel_calls=tf.data.AUTOTUNE)
                val_ds_run = val_ds.map(lambda x, y: (tf.repeat(x, 3, axis=-1), y), num_parallel_calls=tf.data.AUTOTUNE)
                test_ds_run = test_ds.map(lambda x, y: (tf.repeat(x, 3, axis=-1), y), num_parallel_calls=tf.data.AUTOTUNE)
                input_shape = (64, 64, 3)
            else:
                train_ds_run = train_ds
                val_ds_run = val_ds
                test_ds_run = test_ds
                input_shape = (64, 64, 1)
                
            # Batch and prefetch
            train_ds_run = train_ds_run.shuffle(buffer_size=1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
            val_ds_run = val_ds_run.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            test_ds_run = test_ds_run.batch(batch_size).prefetch(tf.data.AUTOTUNE)
            
            # Create model
            if exp["name"] == "Custom_CNN":
                model = create_custom_cnn(input_shape, num_classes)
            else:
                model = create_mobilenet_v2(input_shape, num_classes)
                
            # Log model summary
            summary_list = []
            model.summary(print_fn=summary_list.append)
            summary_str = "\n".join(summary_list)
            mlflow.log_text(summary_str, "model_summary.txt")
            
            # Callbacks
            early_stop = keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=args.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            )
            reduce_lr = keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1
            )
            
            # Callback to log training metrics per epoch to MLflow
            class MLflowCallback(keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    if logs:
                        for metric_name, val in logs.items():
                            mlflow.log_metric(metric_name, val, step=epoch)
                            
            # Train model
            history = model.fit(
                train_ds_run,
                validation_data=val_ds_run,
                epochs=epochs,
                callbacks=[MLflowCallback(), early_stop, reduce_lr],
                verbose=1
            )
            
            # Evaluate on test set
            test_loss, test_acc = model.evaluate(test_ds_run, verbose=0)
            logging.info(f"Test Accuracy: {test_acc:.4f}, Test Loss: {test_loss:.4f}")
            mlflow.log_metric("test_accuracy", test_acc)
            mlflow.log_metric("test_loss", test_loss)
            
            # Predict
            preds = model.predict(test_ds_run)
            y_pred = np.argmax(preds, axis=-1)
            
            # Translate back to absolute class indices for reporting
            y_test_abs = np.array([model_to_class_map[idx] for idx in y_test])
            y_pred_abs = np.array([model_to_class_map[idx] for idx in y_pred])
            
            # Generate metrics artifacts
            report_file, plot_file = plot_and_save_artifacts(y_test_abs, y_pred_abs, exp["name"], labels_dict)
            mlflow.log_artifact(report_file)
            mlflow.log_artifact(plot_file)
            
            # Log keras model with signature
            try:
                from mlflow.models import infer_signature
                # Extract a sample batch from test_ds_run for signature inference
                sample_batch, _ = next(iter(test_ds_run))
                sample_input = sample_batch.numpy()
                sample_output = model.predict(sample_input[:1], verbose=0)
                signature = infer_signature(sample_input[:1], sample_output)
                mlflow.keras.log_model(model, "model", signature=signature)
            except Exception as e:
                logging.warning(f"Could not log model signature: {e}")
                mlflow.keras.log_model(model, "model")
            
            # Save the final validation accuracy of this model
            val_acc = history.history["val_accuracy"][-1]
            logging.info(f"Experiment {exp['name']} final Validation Accuracy: {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_name = exp["name"]
                
                # Save model and config immediately to disk, freeing RAM references
                os.makedirs("models", exist_ok=True)
                best_model_path = os.path.join("models", "model.keras")
                logging.info(f"Saving the best model ({best_model_name}) with Val Acc {best_val_acc:.4f} to {best_model_path}")
                model.save(best_model_path)
                
                config_path = os.path.join("models", "model_config.json")
                model_config = {
                    "best_model_name": best_model_name,
                    "input_shape": list(model.input_shape[1:]),
                    "num_classes": num_classes,
                    "class_idx_map": {str(k): int(v) for k, v in model_to_class_map.items()}
                }
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(model_config, f, indent=4)
                    
        # Explicitly clean up Keras model and local variables
        del model
        gc.collect()
        
    logging.info("Model training and logging completed successfully.")
        
if __name__ == "__main__":
    main()
