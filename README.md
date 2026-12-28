# Pyrovision

A machine learning model that estimates forest fire risk from the weather, and a study of what starts wildfires.

Give it temperature, humidity, wind and rain, and it returns a fire probability with a LOW, MEDIUM or HIGH rating. Built for an AI and ML hackathon.

![Causes of wildfires in the dataset](docs/cause_analysis.png)

## What is in the repository

| File | What it does |
| --- | --- |
| `notebooks/explore_data.py` | First look at the datasets |
| `notebooks/train_model.py` | First model, a random forest |
| `notebooks/cause_analysis.py` | Causes, sizes and peak months of 1.71 million US fire records |
| `notebooks/improved_model.py` | Compares three models and adds the risk rating |
| `models/weights/` | Saved models |

## Results

| Model | AUC |
| --- | --- |
| Random forest (used) | 0.938 |
| Logistic regression | 0.937 |
| Gradient boosting | 0.909 |

The random forest has an F1 score of 0.794.

Read these numbers with care. The Algerian dataset has real fire labels. The Australian weather data does not, so its hot, dry and windy days were labelled as fire risk by a rule. Part of the score therefore shows how well the model learned that rule.

In the US records, debris burning is the most common recorded cause at 25%, and fires started by lightning are the largest, at 312 acres on average.

## Run it locally

You need Python 3.10 or newer. The datasets are not in the repository because of their size. Download them into these folders:

| Dataset | Folder |
| --- | --- |
| Algerian Forest Fires | `data/raw/algeria/` |
| Rain in Australia (`weatherAUS.csv`) | `data/raw/weather/` |
| 1.88 Million US Wildfires (`FPA_FOD_20170508.sqlite`) | `data/raw/viirs/` |

```bash
git clone https://github.com/AbhishekYadav65/pyrovision.git
cd pyrovision
pip install pandas numpy scikit-learn matplotlib
cd notebooks
python improved_model.py
```

## Status

The model and the cause study are finished. A fire spread simulation, an API and a map were planned but are not built.
