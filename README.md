<p align="center">
  <img src="assets/froth.png" alt="Froth Logo" width="200"/>
</p>

# froth: Superbubble Identification with Graph Neural Networks

---

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

---

Identify supernova-driven bubbles or general underdense regions in simulation snapshots or galaxy images using trained graph neural networks. The models can take either gas data or image intensity as input features. Currently validated on high-resolution Arepo galaxy simulations with target cell volumes of 10<sup>3</sup>, 10<sup>4</sup> and 10<sup>5</sup> pc<sup>3</sup>, as well as JWST galaxy images in the F770W and F1130W bands.

This package implements the method described in the paper:

*Coming soon.*

---

## Currently Available Models

| Model | Type | Input | Features |
|-------|------|-------|----------|
| `aerate_3d` | 3D | simulation snapshot | gas density & temperature |
| `aerate_2d` | 2D | galaxy image | surface density |

---

## Installation

Install from source:

```bash
git clone https://github.com/sytan177/froth.git
cd froth
pip install -e . 
```

## Requirements
- Python 3.9+

### Core Dependencies
- numpy
- scipy
- torch
- torch-geometric
- torch-scatter
- torch-sparse
- scikit-learn
- h5py
- numba
- joblib
- pyyaml

### For galaxy images
- astropy
- scikit-image

## Quick Start

See [`examples/getting_started.ipynb`](examples/getting_started.ipynb) for a practical walkthrough covering simulation snapshots and observational images.

```python
from froth import SnapData, ImageData, SnapConfig, ImageConfig, BubbleClassifier, BubbleExtractor

# simulation snapshot
snap = SnapData(snapshot_data, config_file='config.yaml')
classifier = BubbleClassifier(model_name='aerate_3d', processing_config=SnapConfig(n_jobs=4))
classifier.aerate_snapshot(snap, save_results=True)

extractor = BubbleExtractor(snap,
                            inner_params={'peel_iteration': 5, 'single_connect': 1,
                                          'connect': 2, 'threshold': 0.2},
                            shell_params={'max_layer': 6, 'inner_connect': 1,
                                          'connect': 2, 'max_iter': 10})
extractor.knock_snapshot()    # -> snap.bubble_groups

# observational image
image = ImageData.from_file('path_to_file.fits')
classifier = BubbleClassifier(model_name='aerate_2d', processing_config=ImageConfig(batch_size=200000))
classifier.aerate_image(image)

extractor = BubbleExtractor(image,
                            inner_params={'threshold': 0.25, 'min_tree_size': 2, 'min_bubble_size': 4},
                            shell_params={'max_layer': 10, 'connect': 2})
extractor.knock_image()       # -> image.bubble_groups
```

## Contributing

We welcome bug fixes, new features and contributions testing the code on different simulation setups and codes. Simply fork the repository and send us a pull request with your changes. Tests would be much appreciated.
