# Obesity Risk Prediction

Predicts seven weight categories from lifestyle and body measurements, comparing six machine learning algorithms with neural networks. A second notebook groups people by eating habits with K-Means.


## Data

[Kaggle Playground Series S4E2: Multi-Class Prediction of Obesity Risk](https://www.kaggle.com/competitions/playground-series-s4e2/data)

| File | Rows | Content |
|---|---|---|
| `train.csv` | 20,758 | 16 features and the target `NObeyesdad` |
| `test.csv` | 13,840 | 16 features, no target |

The dataset is synthetic, expanded from the UCI obesity dataset. Download both files from Kaggle and place them next to the notebooks.

## Method

**`01_classification.ipynb`**
1. Add BMI (weight / height²) and encode the categorical columns
2. Split the labelled data: 9,317 rows for training, 4,590 for testing
3. Tune AdaBoost and Random Forest with `GridSearchCV` (3-fold); train Decision Tree, SVM, KNN and LightGBM with default settings
4. Train a PyTorch neural network (256 → 128 → 7, dropout 0.5, 100 epochs) on a 67 / 16.5 / 16.5 split, and a scikit-learn MLP

**`02_clustering.ipynb`**

K-Means on high-calorie food (`FAVC`), vegetable (`FCVC`) and water (`CH2O`) consumption, with the elbow method, a PCA plot and the silhouette score.

## Results

| Model | Accuracy on held-out data |
|---|---|
| **Random Forest (default)** | **0.903** |
| Random Forest (tuned) | 0.898 |
| LightGBM | 0.898 |
| PyTorch neural network | 0.88 * |
| KNN | 0.873 |
| scikit-learn MLP | 0.861 * |
| Decision Tree | 0.830 |
| SVM | 0.812 |
| AdaBoost | 0.750 |

\* Trained on more rows and tested on a different split, so not directly comparable with the others.

Random Forest and LightGBM perform about equally well. K-Means with three clusters gives a silhouette score of 0.47.

## Limitations

- The weight categories are closely tied to BMI, and height and weight are among the inputs. The model mostly recovers the current weight category rather than predicting future risk.
- The data is synthetic, so results may not hold for real patients.
- `CAEC` and `MTRANS` are encoded separately in the train and test files, so some of their codes do not match. This affects the predictions for the unlabelled `test.csv` file, not the accuracies above.
- Features are not scaled, which can hold back SVM, KNN and the neural networks.

## How to run

Tested with Python 3.13, pandas 3.0 and scikit-learn 1.9.

```bash
pip install -r requirements.txt
jupyter notebook
```

## Next steps

- Use one encoder fitted on the training data for both files
- Scale the features and tune LightGBM
- Compare all models on the same splits with cross-validation
