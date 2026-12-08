# Dogs vs. Cats Classification

A binary image classifier built from scratch with Keras CNN layers. TensorFlow is the intended backend; the included demonstration was executed using Keras 3 with the PyTorch backend because TensorFlow was unavailable in the authoring environment.

## Features
- Decode and validate images, exclude corrupt files, exact pixel duplicates and conflicting labels.
- Stratified 70/15/15 train/validation/test split; lazy batch generator (`keras.utils.PyDataset`).
- RGB resizing to 64×64, rescaling, random horizontal flip, rotation, zoom and contrast (training only).
- Three convolution/max-pooling blocks, flatten, dense, dropout and sigmoid; Adam and binary cross-entropy.
- Early stopping, training/validation curves, confusion matrix, precision, recall and macro F1.
- Saved Keras model and command-line prediction with error handling.

## Setup (Python 3.10 or 3.11 recommended)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
Use the default TensorFlow backend (no KERAS_BACKEND override). TensorFlow installation requirements vary by platform. For the tested alternative, install `keras>=3,<4`, `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `Pillow`, and `jupyter` and set `KERAS_BACKEND=torch` before importing Keras (PowerShell: `$env:KERAS_BACKEND='torch'`; bash: `export KERAS_BACKEND=torch`).

## Dataset and actual training
Download the Microsoft Kaggle Cats and Dogs dataset from https://www.microsoft.com/en-in/download/details.aspx?id=54765 . Extract the archive so the project contains:
```
data/PetImages/Cat/*.jpg
data/PetImages/Dog/*.jpg
```
Review the dataset terms before redistribution. The photo dataset is not bundled; exact duplicate detection does not eliminate all near duplicates or multiple photos of the same animal. The official dataset download failed due to DNS/network restrictions here. The starter-code URL was not supplied, so the source is independently implemented.

```bash
python train.py --epochs 12 --batch-size 32
python predict.py --image path/to/photo.jpg
```
Alternatively open `dogs_cats_classification.ipynb` using `jupyter notebook`, set `DEMO=False` in the configuration cell, then restart and run all cells. GPU is optional but helpful. The model is a closed-set classifier: it will assign a cat/dog label even to unrelated valid images; scores are not calibrated probabilities.

## Demonstration and tests
```bash
python train.py --demo --epochs 4 --batch-size 16
python -m unittest discover -s tests -v
python predict.py --model outputs/demo/cats_dogs.keras --image data/demo/Cat/0001.png
```
The included 162 artificial cartoon files contain 1 corrupt file and 1 duplicate, leaving 160 distinct images. The 112/24/24 split yielded 100% held-out accuracy and 1.0 macro F1 after four epochs using the Keras PyTorch backend. These simple patterns are **not animal photographs**. Results only demonstrate the software pipeline; real photograph accuracy and TensorFlow-specific execution remain unverified. Seven unit tests check cleaning, missing folders, disjoint splits, invalid images, batches, model output and saved model loading. CLI error handling was also exercised. Real-dataset training outputs are written separately to `outputs/real`.

![Synthetic validation accuracy](outputs/demo/02_accuracy_curves.png)
![Synthetic held-out confusion matrix](outputs/demo/04_confusion_matrix.png)
![Synthetic prediction examples](outputs/demo/06_prediction_examples.png)

## Submission
1. Train on the actual dataset and verify charts and metrics in `outputs/real`.
2. Replace the demonstration-only result summary with the actual measured results and add real prediction screenshots permitted by dataset terms.
3. Create a public GitHub repository named `dogs-vs-cats-classification` and run:
```bash
git init
git add .
git commit -m "Dogs vs Cats CNN Classification"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/dogs-vs-cats-classification.git
git push -u origin main
```
Do not upload the original photo dataset or restricted images. Submit the real repository URL. The repository is not created automatically.

## Grading checklist
Core functionality (4): CNN, batches, augmentation, training and prediction. Code quality and error handling (2): modular code, validation, CLI errors. Testing (2): unit tests and held-out evaluation. Documentation (2): setup, source, screenshots, metrics and limitations.

## References
- https://www.microsoft.com/en-in/download/details.aspx?id=54765
- https://keras.io/examples/vision/image_classification_from_scratch/
- https://keras.io/api/utils/python_utils/
- https://www.tensorflow.org/tutorials/images/classification
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://docs.github.com/en/get-started/start-your-journey/hello-world
