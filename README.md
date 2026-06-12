# Bangla Handwritten Word Recognition System

A production-quality system for recognizing handwritten Bangla words. This project is built using **TensorFlow/Keras**, **OpenCV**, **Streamlit**, and **MLflow**. It supports character segmentation from canvas drawings, multi-model evaluation, experiment tracking, and complete Docker containerization.

---

## Project Overview

Optical Character Recognition (OCR) for Bangla handwritten text is challenging due to the intricate cursive nature, compound characters, and variety in writing styles. This system addresses this by:
1. Allowing users to write Bangla words on an interactive Streamlit canvas.
2. Segmenting the word into individual characters using a computer vision contour detection pipeline.
3. Classifying each segmented character using a trained Convolutional Neural Network (CNN).
4. Reassembling predictions into the final Bangla word.

---

## Dataset

This project utilizes the **BanglaLekha-Isolated** dataset, which consists of 166,105 handwritten isolated Bangla character images across 84 classes:
- **10 Numerals** (০–৯)
- **11 Vowels** (অ–ঔ)
- **39 Consonants** (ক–ঁ)
- **24 Compound Characters** (ক্ষ–স্প)

The system includes an automatic downloader that fetches the dataset ZIP archive (188 MB) from Mendeley Data, with an automatic synthetic image generation fallback for offline or restricted environments.

---

## Architecture

The system supports two experiment configurations for classification:

1. **Custom CNN**:
   - A deep convolutional architecture featuring three convolutional blocks with batch normalization, max-pooling, and dropout (0.5) to prevent overfitting.
   - Ideal for low-latency inference.
   
2. **MobileNetV2 (Transfer Learning)**:
   - A MobileNetV2 base model with ImageNet pre-trained weights (with random initialization fallback if offline).
   - Global average pooling followed by dense classifier heads.
   - Leverages pre-trained feature extractors for high validation accuracy.

---

## Preprocessing Pipeline

To ensure model accuracy and robustness to drawing noise, the following preprocessing pipeline is applied to both dataset images and canvas drawings:
1. **Grayscale Conversion**: Eliminates color channels to reduce parameter footprint.
2. **Gaussian Noise Reduction**: Applies a Gaussian filter (`3x3` kernel) to smooth handwriting strokes.
3. **Adaptive Thresholding**: Binarizes the image to separate text (foreground) from canvas (background).
4. **Aspect Ratio Padding**: Centers character crops into a square with margins, preserving character proportions and preventing squishing.
5. **Resizing**: Standardizes image shapes to `64x64` pixels.
6. **Normalization**: Rescales pixel values to `[0, 1.0]`.

---

## Character Segmentation Strategy

The dataset contains only isolated characters. To recognize multi-character words drawn by the user, a robust image segmentation algorithm is implemented in [app.py](app.py):
1. **Binarization**: Converts canvas inputs to a binary mask where strokes are white (`255`) and the background is black (`0`).
2. **Morphological Closing**: Connects broken stroke lines using a `3x3` rectangular structuring element.
3. **Contour Extraction**: Applies contour detection via `cv2.findContours` to identify distinct bounding boxes for each character.
4. **Filtering**: Removes small, low-area contours (drawing noise, dots) below a threshold.
5. **Left-to-Right Sorting**: Sorts characters by their bounding box `X` coordinate to ensure correct Bangla reading order.
6. **Square Padding & Resize**: Pads each crop to square dimensions and resizes it to `64x64` before feeding it to the model.

---

## Streamlit Interface

The web application is built on **Streamlit** with a glassmorphism dark-themed dashboard:
- **Streamlit Drawable Canvas**: Responsive drawing area with customizable brush thickness.
- **Visual Pipeline**: Displays intermediate steps of the character segmentation (Original, Thresholded, Bounding Boxes).
- **Segmented Previews**: Previews cropped characters individually.
- **Metrics Listing**: Displays confidence scores per character.
- **Combined Word View**: Renders the final predicted word in large Bangla Unicode text.

---

## MLflow Experiment Tracking

The system tracks all model parameters and training metrics locally under `artifacts/mlflow/`.

For both training runs, it logs:
- **Hyperparameters**: Learning rate, epochs, batch size, optimizer.
- **Training Metrics**: Accuracy and loss logged at each epoch.
- **Evaluation Metrics**: Validation loss, validation accuracy, test loss, and test accuracy.
- **Plots**: Test set confusion matrix heatmap.
- **Text Logs**: Model summary architecture and classification reports.
- **Saved Models**: Native Keras models.

---

## Installation

### Prerequisites
- Python 3.10 or 3.11
- Pip package manager

### Steps
1. Clone this repository or open the project folder.
2. Install the python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Train the Models
Train both Custom CNN and MobileNetV2 configurations. The script automatically saves the model with the highest validation accuracy to `models/model.keras`.

**Run standard training:**
```bash
python train.py
```

**Run fast demo mode** (uses a small synthetic dataset and 2 epochs for instant validation):
```bash
python train.py --demo
```

### 2. View MLflow Dashboard
Inspect the experiment runs, loss curves, and model performance metrics:
```bash
mlflow ui --host 0.0.0.0 --port 5000
```
Then navigate to `http://localhost:5000` in your web browser.

### 3. Run Streamlit Application
Launch the web interface locally:
```bash
streamlit run app.py
```

---

## Docker Setup

To build and run the application in a fully isolated container:

1. **Build the image**:
   ```bash
   docker build -t bangla-ocr-app:0.1 .
   ```

2. **Run the container**:
   ```bash
   docker run -p 8501:8501 bangla-ocr-app:0.1
   ```
3. Open your browser and go to `http://localhost:8501`.

---

## Results

Typical training metrics achieved:
- **Custom CNN**: ~90-92% accuracy on the test set.
- **MobileNetV2**: ~93-95% accuracy on the test set.
- Comparison metrics and confusion matrices are logged as run artifacts in the MLflow tracking dashboard.

---

## Limitations

- **Overlap Sensitivity**: Characters drawn with overlapping bounding boxes (e.g. conjuncts overlapping basic letters) may be grouped as a single segmented image.
- **Modifier Placement**: Vowel modifiers (kars) that are detached from the main character might be segmented as standalone characters.
- **CPU Speed**: MobileNetV2 inference is slightly slower on standard CPUs compared to the Custom CNN.

---

## Future Improvements

- **Connected Component Analysis**: Implement advanced projection profile analysis or watershed segmentation to handle overlapping characters.
- **Contextual Correction**: Integrate a Bangla n-gram language model or dictionary checker to correct misclassified characters based on lexicon probabilities.
- **Transformer-based End-to-End OCR**: Implement a CRNN (CNN + RNN) or Vision Transformer (ViT) architecture to perform word recognition directly without explicit character segmentation.

---

## Screenshots

### Streamlit Application
![Streamlit App Interface](screenshots/streamlit_app.jpg)

### MLflow Dashboard
![MLflow Experiment Runs](screenshots/mlflow_experiment.jpg)
