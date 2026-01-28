# SAT-4 Airborne Image Classification (k-NN & SVM)

This project explores classical machine learning methods for satellite image
classification using the SAT-4 airborne dataset. The goal is to compare
k-Nearest Neighbors (k-NN) and Support Vector Machines (SVM) under two
feature representations: raw pixel values and engineered HSV + NIR features.

## Dataset
- 28×28 RGB + Near-Infrared (NIR) satellite images
- 4 land-cover classes: barren land, trees, grassland, none
- Dataset provided as part of Cornell ECE 2720 (not included in this repo)

## Methods
- k-NN classification with varying k
- SVM with RBF kernel and regularization parameter C
- Feature engineering using mean and standard deviation of HSV and NIR channels
- Comparison of accuracy, runtime, and overfitting behavior

## Results
- Raw pixel space (3136 features) shows overfitting at small k / large C
- Engineered feature space (8 features) improves generalization and runtime
- Best models:
  - k-NN (features): k = 2
  - SVM (features): C = 57
- Final SVM model uses 674 support vectors

## Files
- `classify.py` – end-to-end experiment pipeline
- `figure1.pdf` – k-NN on pixel values
- `figure2.pdf` – SVM on pixel values
- `figure3.pdf` – k-NN on feature space
- `figure4.pdf` – SVM on feature space
- `samples/` – example correct/incorrect classifications and support vectors

## Tools
Python, NumPy, SciPy, scikit-learn, matplotlib, PIL

## Author
Boubakar Diallo – Cornell Engineering
