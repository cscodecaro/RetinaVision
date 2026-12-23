# RetinaVision: OCT Image & Clinical Annotation

A small educational computational ophthalmology project extending an earlier UniProt variant annotation prototype. It explores retinal OCT image classification, simple image descriptors, and a fictional clinical annotation workflow. It is not a clinical tool.

## Research question

Can a small convolutional neural network (CNN) distinguish four OCTMNIST categories (CNV, DME, drusen and normal), and how does its performance compare with a frozen pretrained DINOv2 encoder and a trained linear classifier?

## What the app does

- Explore public test images or upload a public research OCT image.
- Compute mean intensity, contrast (standard deviation), and mean absolute adjacent-pixel difference (edge strength).
- Display the CNN's four softmax scores after training.
- Show held-out accuracy, macro F1, per-class precision/recall/F1, confusion matrix, loss curves, and descriptive feature summaries.
- Optionally compare the CNN with a DINOv2 linear probe using the same dataset splits.
- Save fictional clinical observations (ETDRS letters, fluid, drusen, medication, visit) in the current session and export a CSV. An image descriptor can be attached as an illustrative association, not a real patient linkage.

## Run locally

Use Python 3.11 in a fresh environment. On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py --model cnn
python -m streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate` instead. The first training run downloads the official 64x64 OCTMNIST archive from Zenodo and checks its published MD5. If automatic download fails, manually download `octmnist_64.npz` from https://zenodo.org/records/10519652 and place it in `data/`. The archive is substantially larger than the subset used for training. The full train image array is temporarily read into memory before sampling. No GPU is required for the CNN; if PyTorch installation is difficult on your machine, use a Colab notebook with a GPU to run the same scripts. `--device mps` can be tried on compatible Apple Silicon machines.

Default run: stratified 3,000 training and 600 validation images, all 1,000 official test images, six epochs, seed 42. The source dataset has 97,477 train, 10,832 validation, and 1,000 test images. Set `--train-size 0 --val-size 0` to use the full official training/validation splits. The smaller default is deliberate. For a quick development run, use `--train-size 400 --val-size 100 --epochs 1`; do not present this as the final comparison. The test split is held out from training and checkpoint selection; avoid repeatedly tuning settings against test results.

## Optional: compare with a vision foundation model

After the CNN works, install the optional dependency and run:

```bash
python -m pip install -r requirements-foundation.txt
python train.py --model dinov2 --epochs 12
```

This downloads `facebook/dinov2-small` from Hugging Face, freezes its encoder, extracts the CLS embedding from each image, and trains only a PyTorch linear layer. This is **linear probing**, not end-to-end fine-tuning. DINOv2 is a general-purpose vision foundation model, not a retina-specific model. The default split sizes and seed match the CNN; use the same `--train-size`, `--val-size` and `--seed` for a fair comparison. Embedding extraction can be slow on CPU; a Colab GPU is recommended. The DINOv2 head and evaluation are saved, but the Streamlit app serves CNN inference only, so the deployed app does not need to download the foundation model.

## Deploy to Streamlit Community Cloud

1. Train the CNN locally or in Colab. Optionally train DINOv2. Confirm `artifacts/` contains the generated `.pt`, `_metrics.json`, `_history.csv`, `examples.npz`, and `test_features.csv` files. Do not commit the large `data/` directory.
2. Create a GitHub repository (for example `retinavision-oct`). Upload the project files and generated artifacts, including the small CNN weights. The `legacy/` folder is optional; it preserves the earlier pasted code as text, not as a runnable module.
3. Go to https://share.streamlit.io/ and sign in with GitHub. Create an app, select your repository and branch, and set the main file to `app.py`. Choose Python 3.11 if available. Deploy.
4. Open the deployed link in a private browser window and verify the image examples, CNN scores, evaluation page, synthetic annotation form, and CSV export. Only add the URL to your application after verifying it.

If the cloud build has trouble installing PyTorch, use a Linux CPU wheel from the official PyTorch installation instructions (https://pytorch.org/get-started/locally/) and adapt the deployment requirements. The app does not train models on the server or store real patient data.

## Methods and reproducibility

- Input: grayscale 64x64 images scaled to [0, 1]. Public uploads are center-cropped and resized; they may not match the dataset distribution.
- CNN: two convolutional layers, ReLU, max pooling, a small fully connected classifier and dropout. Weighted cross-entropy addresses class imbalance; Adam updates trainable parameters.
- DINOv2: official image processor, frozen encoder, CLS embeddings, trainable linear classifier with the same weighted loss.
- Preserve official train/validation/test splits; stratified sampling within train and validation only. Seed the random generators. Choose the best epoch by validation macro F1 and evaluate the held-out test set after selection. The saved split signature checks that both models used identical subsets. Exact reproducibility across devices and software versions is not guaranteed.
- Report accuracy and macro F1 (equal weight per class), per-class metrics, and confusion matrix. Feature summaries use test reference labels and are descriptive only. No statistical significance or causal claims are made.
- `artifacts/` contains actual generated results after training. No pretrained CNN checkpoint or measured performance is included in the initial package. Record your actual results, environment and interpretation after running it.

## Limitations

- OCTMNIST is a cross-sectional image classification benchmark, not a longitudinal treatment or disease progression dataset. No real ETDRS, medication, follow-up or patient-level clinical linkage is supplied here.
- Official splits are retained; patient-level independence within these splits has not been independently audited in this project.
- 64x64 images lose fine anatomical detail. Intensity, contrast and edge strength are generic image descriptors, not validated biomarkers, retinal thickness, fluid volume or lesion segmentation.
- Softmax scores are not calibrated clinical probabilities. No external validation, prospective evaluation or clinical utility is established.
- Only OCT is analyzed. Fundus photography, longitudinal progression, retina-specific foundation models (e.g. RETFound), and full fine-tuning are possible future work, not implemented features.
- Synthetic annotations are session-only and are not training labels or real clinical records. Do not upload identifiable or confidential images.

## Files

- `app.py`: Streamlit interface and synthetic CSV annotations.
- `model.py`: preprocessing, Dataset, quantitative descriptors, CNN and inference.
- `train.py`: download, data sampling, training, evaluation, optional DINOv2 feature extraction.
- `test_project.py`: offline smoke tests using random arrays; not scientific results.
- `artifacts/`: generated model weights, results and a few attributed public test examples.
- `legacy/original_variant_annotation.txt`: original pasted prototype, preserved for reference.

## Data and model citations

- Yang, J. et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
- MedMNIST+ dataset, https://doi.org/10.5281/zenodo.10519652 (OCTMNIST, CC BY 4.0: https://creativecommons.org/licenses/by/4.0/). The app's example images are from this dataset, resized by the dataset authors to 64x64; the app displays the preprocessed versions.
- Kermany, D. S. et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell* 172, 1122–1131.e9 (2018). https://doi.org/10.1016/j.cell.2018.02.010
- Oquab, M. et al. DINOv2: Learning Robust Visual Features without Supervision (2023). https://arxiv.org/abs/2304.07193 ; model: https://huggingface.co/facebook/dinov2-small
