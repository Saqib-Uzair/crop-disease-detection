# Thesis Implementation Summary

Source: `../IOT Based Multi Crop Disease Detection Final Version.pdf`.

## Extracted Technical Requirements

- Problem: detect crop diseases from leaf images and make the result accessible to farmers.
- Model: ResNet50 selected after trying InceptionV3, Xception, CNN, and SVM-style approaches.
- Input size: `224x224`.
- Batch size: `32`.
- Dataset sources: public internet datasets including Kaggle, UCI Machine Learning Repository,
  Google Dataset Search, and other open repositories.
- Preprocessing: resize, normalize/rescale, remove unclear images, balance classes where possible.
- Augmentation: rescale, shear range `0.2`, zoom range `0.2`, horizontal flip.
- Application: Flutter Android app with image capture, backend/model integration, and result display.
- Mobile model format: TensorFlow Lite with size optimization/quantization.
- Edge discussion: sensing, edge computing, network, and application layers; not fully implemented
  in the thesis because of device, connectivity, security, and management constraints.

## Dataset Table

The thesis reports these crop-level counts:

| Crop | Labels in table | Original | Augmented | Train | Validation |
|---|---:|---:|---:|---:|---:|
| Banana | 4 | 586 | 937 | 777 | 160 |
| Chillies | 5 | 227 | 459 | 400 | 59 |
| Cotton | 6 | 1,537 | 2,637 | 2,400 | 237 |
| Cucumber | 7 | 4,678 | 6,729 | 5,600 | 1,129 |
| Rice | 4 | 1,845 | 3,355 | 2,684 | 671 |
| Sunflower | 4 | 125 | 355 | 253 | 102 |
| Sugarcane | 3 | 196 | 459 | 350 | 109 |
| Tomato | 9 in table, 11 listed in text | 14,876 | 27,713 | 21,985 | 5,728 |
| Total | 42 in table | 24,070 | 42,644 | 34,399 | 8,245 |

The label schema in `data/class_schema.csv` includes every label name extracted from the
table text. Edit that CSV if you want to enforce the 42-label thesis count.

## Reported Results

| Model | Thesis accuracy |
|---|---:|
| Inception | 47% |
| Xception | 62% |
| CNN | 83% |
| ResNet50 | 96% |

The thesis also reports ResNet50 accuracy `96%`, precision `80%`, recall `20%`, F1
`0.94`, RMS `1.71`, and MAE `2.0`. These values are treated as historical thesis
baseline numbers, not as reproduced results from this codebase.
