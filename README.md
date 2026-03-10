# Plant Disease Classification

This project classifies plant leaf diseases using the PlantVillage dataset and compares classical machine learning methods against a deep learning transfer learning approach. The notebook evaluates handcrafted image features with traditional classifiers and demonstrates that a fine-tuned ResNet50 model provides substantially better performance for this image classification task.

## Project Overview

The project is implemented in a single Jupyter notebook and covers the full workflow:

- loading and organizing the PlantVillage image dataset
- extracting handcrafted visual features for classical machine learning
- training and evaluating SVM, Random Forest, and k-NN baselines
- fine-tuning a pretrained ResNet50 model with PyTorch
- comparing models using accuracy, precision, recall, and F1-score
- visualizing CNN attention with Grad-CAM++ for interpretability

## Dataset

- Source: [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Size: approximately 20.6k images
- Classes: 15 disease and healthy leaf categories
- Crops included: pepper, potato, and tomato

The dataset contains labeled leaf images across the following categories:

- Pepper bell bacterial spot
- Pepper bell healthy
- Potato early blight
- Potato late blight
- Potato healthy
- Tomato bacterial spot
- Tomato early blight
- Tomato late blight
- Tomato leaf mold
- Tomato septoria leaf spot
- Tomato spider mites
- Tomato target spot
- Tomato yellow leaf curl virus
- Tomato mosaic virus
- Tomato healthy

## Methods

### 1. Classical Machine Learning Pipeline

The notebook extracts three types of handcrafted features from each image:

- color histograms for color distribution
- HOG features for shape and texture
- Gabor filter responses for directional texture information

These features are standardized and used to train three baseline models:

- Support Vector Machine (RBF kernel)
- Random Forest
- k-Nearest Neighbors

### 2. Deep Learning Pipeline

The deep learning approach uses transfer learning with a pretrained ResNet50 model:

- input images resized to 224 x 224
- data augmentation with horizontal flips, rotation, and color jitter
- ImageNet normalization
- final fully connected layer replaced for 15-class classification
- mixed precision training with PyTorch AMP

### 3. Explainability

Grad-CAM++ is used to visualize which image regions influenced CNN predictions, helping interpret whether the model focuses on meaningful disease-related patterns such as lesions, discoloration, and spots.

## Results

The notebook reports the following final test results:

| Model | Accuracy | Precision | Recall | F1-Score |
| --- | ---: | ---: | ---: | ---: |
| SVM | 0.667 | Not explicitly summarized separately | Not explicitly summarized separately | 0.663 |
| Random Forest | 0.672 | Not explicitly summarized separately | Not explicitly summarized separately | 0.659 |
| k-NN | 0.365 | Not explicitly summarized separately | Not explicitly summarized separately | Not explicitly summarized separately |
| CNN (ResNet50) | 0.964 | 0.968 | 0.964 | 0.965 |

### Key Takeaway

The transfer-learned ResNet50 model clearly outperformed the classical baselines. This indicates that deep learning is more effective than handcrafted-feature methods for capturing subtle visual disease patterns in plant leaf imagery.

## Repository Structure

```text
.
|-- Plant_Disease_Classification.ipynb
|-- README.md
```

## Tech Stack

- Python
- Jupyter Notebook
- NumPy and Pandas
- OpenCV, PIL, scikit-image, SciPy
- scikit-learn
- PyTorch and torchvision
- Matplotlib and Seaborn
- pytorch-grad-cam

## How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn tqdm opencv-python pillow scikit-image scipy scikit-learn torch torchvision pytorch-grad-cam
```

### 3. Download the dataset

Download the PlantVillage dataset from Kaggle:

https://www.kaggle.com/datasets/emmarex/plantdisease

Extract it locally and update the dataset path inside the notebook:

```python
DATA_PATH = r'C:\Users\aadit\Image Data\PlantVillage'
```

Replace that path with the location of the dataset on your machine.

### 4. Run the notebook

Open [Plant_Disease_Classification.ipynb](Plant_Disease_Classification.ipynb) in Jupyter or VS Code and run the cells in order.

## Notes

- The notebook samples up to 300 images per class when the dataset exceeds 10,000 images in order to reduce training time.
- GPU acceleration is used automatically when CUDA is available.
- The current implementation is notebook-based and does not yet include a separate training script or deployment pipeline.

## Possible Improvements

- add model checkpoint saving and loading
- export the best trained CNN for inference
- build a lightweight prediction app with Streamlit or Flask
- perform hyperparameter tuning for both classical and deep learning models
- add per-class precision and recall reporting

## Acknowledgements

- PlantVillage dataset provided via Kaggle by emmarex
- Original dataset source acknowledged on Kaggle from the PlantVillage repository maintained by spMohanty

