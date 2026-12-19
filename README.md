# H-LCDTNet-RF: lung cancer screening from tongue images

Code for the paper "SAM-Assisted LCDTNet: A Hybrid Deep Learning and Random Forest Framework for Smartphone-Based Lung Cancer Screening from Tongue Images".

**Research use only. This is not a medical device and gives no diagnosis. A "healthy pattern" does not rule out disease.**

| Folder | Content |
|---|---|
| `notebooks/` | First round of the experiments: model, settings and comparison models. Outputs were removed because they show participant images |
| `evaluation/` | Scripts of the final evaluation, after nine people who had been entered twice were joined, numbered in the order in which they are run. They use the model code of the notebook |
| `results/` | Final people and folds, test scores of all models for the 595 images (numbers only) and the result tables |
| `application/` | Source of the phone prototype (web code and Android shell) |

In the files the final model is named `H-LCDTNet-ZRF`. In the paper it is called **H-LCDTNet-RF**.

The tongue images are not included, to protect the privacy of the participants. They are available on request for non-commercial research as the FTongue-4 dataset on Zenodo (restricted access): https://doi.org/10.5281/zenodo.25425230 The model files of the application are not in this folder because of their size. They belong in `application/web/models/`.

Main packages: Python 3, TensorFlow/Keras, scikit-learn, OpenCV, scikit-image, SHAP, LIME.

To build the Android application, set the environment variable `SDP_KEYSTORE_PASSWORD` and use your own signing key in `application/mobile/keystore/`.

## Running in Google Colab

1. Copy this repository and the FTongue-4 images (healthy and lung cancer subsets, obtained through Zenodo) to `MyDrive/H-LCDTNet_Project/` in Google Drive.
2. Open `notebooks/H-LCDTNet-RF_training_and_evaluation.ipynb` in Colab and run the cells in order. The notebook mounts Drive and reads the images from there.
3. The scripts in `evaluation/` repeat the final evaluation. Run them in a Colab cell in the order of their numbers, for example `exec(open('/content/drive/MyDrive/H-LCDTNet_Project/evaluation/1_backbone_features.py').read())`. Each script mounts Drive and changes to the project folder by itself. Intermediate files are written to `run/` in the project folder.

The file `results/images_people_folds.csv` gives the person and the test fold of every image, so the same folds can be used without running the cleaning step again.

## Citation

The paper is under review at *Discover Computing*. Until it is published, please cite this repository (see `CITATION.cff`).

## License

The code is released under the MIT License. The FTongue-4 images are not part of this repository and are not covered by this license.
