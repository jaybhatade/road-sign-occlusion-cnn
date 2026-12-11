# Road Sign Occlusion CNN

Given a cropped German road sign, this PyTorch model predicts its GTSRB class and flags signs that appear partially covered. Both predictions come from one pass through a shared convolutional network. The repository includes trained weights, so you can try it with a single photograph before downloading the training data.

## Results

The checkpoint trained for eight epochs on 26,640 GTSRB crops. Each of the 12,630 held-out photographs was evaluated twice, once as supplied and once with a synthetic obstruction.

| Metric | Result |
| --- | ---: |
| Sign classification accuracy across all 25,260 views | 77.76% |
| Precision for synthetic occlusion | 95.52% |
| Recall for synthetic occlusion | 99.79% |

At a threshold of 0.5, the model detected 12,603 overlays, missed 27, and flagged 591 original crops. Half the evaluation views contain overlays by design. Precision can change when occlusions are more or less common. [Full evaluation report](run/metrics.json)

## Run a prediction

Use Python 3.12. From PowerShell, clone the project and install the dependencies into a virtual environment.

```powershell
git clone https://github.com/jaybhatade/road-sign-occlusion-cnn.git
cd road-sign-occlusion-cnn
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python predict.py "path/to/sign-crop.jpg"
```

On Linux and macOS, use `.venv/bin/python` for the virtual environment's interpreter. Replace the example image path with a crop containing one sign. Inference loads [the included checkpoint](run/model.pt) and returns JSON with three fields.

| Field | Meaning |
| --- | --- |
| `sign_class_id` | Predicted GTSRB class ID, from 0 to 42 |
| `occlusion_score` | Sigmoid output of the occlusion head, from 0 to 1 |
| `occluded` | True when the score is at least 0.5 |

## Reproduce training and evaluation

```powershell
.venv/Scripts/python train.py --epochs 8 --seed 42 --output runs/reproduction
.venv/Scripts/python -m unittest -v test_pipeline
```

The first training run downloads GTSRB. Subsequent runs reuse the local data. Training uses CUDA when available and otherwise runs on CPU. The output directory receives the final weights and a JSON metrics report. The reference run used Python 3.12.10, PyTorch 2.15.0, torchvision 0.29.2, and Pillow 13.0.0. Results can vary across hardware and library versions. [GTSRB dataset archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html)

## How it works

1. **Prepare sign crops.** Resize each photograph to 32 × 32 RGB pixels. On each training visit, a crop has a 50% chance of receiving simulated leaves, mud, or graffiti. The original sign class is preserved.
2. **Learn both tasks together.** Three convolutional blocks expand from 24 to 48 to 96 channels. Two linear heads share the pooled features. AdamW minimizes the sum of sign cross-entropy and binary occlusion loss with a batch size of 128 and a learning rate of 0.001.
3. **Evaluate on unseen signs.** Keep the official test split separate throughout training. Generate the same overlay for each test crop at a given seed so repeated evaluations use identical pairs.

## Scope

The input must contain a cropped sign. Use on a full street scene requires a separate sign detector. Occlusion labels record whether the pipeline added an overlay. Naturally occurring obstructions have no ground-truth annotation in this evaluation. Deployment on road imagery would require testing against independently labeled natural occlusions.

## Repository guide

| File | Purpose |
| --- | --- |
| [data.py](data.py) | Image preparation, synthetic overlays, and paired test views |
| [model.py](model.py) | Shared CNN and prediction heads |
| [train.py](train.py) | Training, checkpoint creation, and evaluation |
| [predict.py](predict.py) | Single-image inference |
| [test_pipeline.py](test_pipeline.py) | Regression tests for paired views and metric calculations |
