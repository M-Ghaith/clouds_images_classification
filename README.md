# Cloud Image Classification

A CNN-based image classifier that identifies 7 types of clouds from photos using PyTorch.

## Features

- Classifies images into 7 cloud categories: cirriform, clear sky, cumulonimbus, cumulus, high cumuliform, stratiform, and stratocumulus
- Custom CNN with a two-stage architecture: convolutional feature extractor (Conv2d + ELU + MaxPool) + linear classifier
- Data augmentation during training (random flips, rotations, auto-contrast)
- Evaluation with per-class precision and macro/micro recall metrics (53.9% micro precision on test set)

## Tech Stack

- **Python** — core language
- **PyTorch** — model definition, training loop, and data loading
- **torchvision** — `ImageFolder` dataset loader and image transforms
- **torchmetrics** — precision and recall computation
- **Jupyter Notebook** — interactive experimentation

## Quick Start

```bash
# Clone the repository
git clone https://github.com/m-ghaith/clouds_images_classification.git
cd clouds_images_classification

# Install dependencies
pip install torch torchvision torchmetrics matplotlib jupyter

# Launch the notebook
jupyter notebook clouds_.ipynb
```

Ensure the dataset is placed at `clouds/clouds_train/` and `clouds/clouds_test/`, with one subdirectory per class.

## Future Improvements

- [ ] Replace the custom CNN with a pretrained backbone (e.g. ResNet-18) via transfer learning to improve accuracy beyond ~54%
- [ ] Add a learning-rate scheduler and early stopping to the training loop
- [ ] Export the trained model and build a simple inference script for single-image prediction
