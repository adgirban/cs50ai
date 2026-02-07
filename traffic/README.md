# Traffic Sign Classification — Experiment Log

This repository trains a convolutional neural network to classify traffic-sign images from the GTSRB-like folder structure. The script used is `traffic.py`. Below I document an experimentation run where three variants of the model were tested by toggling Batch Normalization and Dropout layers and recording training and evaluation metrics printed to the terminal.

**Dataset & Script**
- Dataset: images in `gtsrb/<category>/` folders (43 categories).
- Script: `traffic.py` — reads images, resizes to `30x30`, one-hot encodes labels, splits with `TEST_SIZE = 0.4`, trains for `EPOCHS = 10`.

**Model baseline**
- Input size: `IMG_WIDTH = 30`, `IMG_HEIGHT = 30`, 3 channels.
- Final layer: `Dense(NUM_CATEGORIES, activation='softmax')`.
- Optimizer: `adam`, loss: `categorical_crossentropy`, metric: `accuracy`.

**What I tried (three variants)**

1) No Batch Normalization, No Dropout
- Description: the model had standard Conv + Pool + Dense layers without BatchNorm or Dropout.
- Terminal result (training/evaluation summary):
  - Training (final epoch) accuracy ≈ 0.9848, loss ≈ 0.0553
  - Evaluation accuracy ≈ 0.9645, loss ≈ 0.1758

2) Dropout only (No Batch Normalization)
- Description: Batch Normalization removed, Dropout kept on the dense layer.
- Terminal result (training/evaluation summary):
  - Training (final epoch) accuracy ≈ 0.9143, loss ≈ 0.2965
  - Evaluation accuracy ≈ 0.9771, loss ≈ 0.0991

3) Both Batch Normalization and Dropout enabled
- Description: Both BatchNormalization layers after pooling and Dropout on the dense layer.
- Terminal result (training/evaluation summary):
  - Training (final epoch) accuracy ≈ 0.9834, loss ≈ 0.0510
  - Evaluation accuracy ≈ 0.9841, loss ≈ 0.0602

**What worked well**
- Combining Batch Normalization and Dropout produced the best overall performance on these runs: high training accuracy and the best evaluation accuracy (≈ 0.9841).
- Using Dropout alone gave noticeably lower training accuracy but in that run it improved the evaluation accuracy over the baseline (suggests stronger regularization may have reduced overfitting in that run).

**Interpretation / brief analysis**
- Batch Normalization typically stabilizes and speeds up training by normalizing layer inputs. It often allows higher learning rates and improves convergence.
- Dropout is a regularizer that reduces co-adaptation of neurons and helps generalization; it may lower training accuracy while improving test accuracy.
- The combination of Batch Normalization (to stabilize / accelerate training) and Dropout (to regularize) gave the best balance for these experiments.

**Layers Used**
- `Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3))` — first convolutional layer that learns 32 filters.
- `MaxPooling2D(pool_size=(2, 2))` — down-samples spatial dimensions after the first conv block.
- `BatchNormalization()` — normalizes activations after the first pooling layer.
- `Conv2D(64, (3, 3), activation='relu')` — second convolutional layer with 64 filters.
- `MaxPooling2D(pool_size=(2, 2))` — down-samples spatial dimensions after the second conv block.
- `BatchNormalization()` — normalizes activations after the second pooling layer.
- `Flatten()` — flattens feature maps into a 1-D vector for the dense layer.
- `Dense(128, activation='relu')` — fully-connected layer with 128 units.
- `Dropout(0.5)` — drops 50% of units from the dense layer during training (regularization).
- `Dense(NUM_CATEGORIES, activation='softmax')` — output classification layer with one unit per category.


