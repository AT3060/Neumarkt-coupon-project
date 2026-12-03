# Neumarkt Coupon Project (PySpark)

A PySpark project on real grocery retail data (dunnhumby - The Complete Journey).
README in progress.

## Scripts
| Script | Step |
|---|---|
| `02_clean_to_parquet.py` | CSV to Parquet with explicit schemas |
| `03_check_anomalies.py` | Investigate suspicious rows |
| `04_build_silver.py` | Apply cleaning decisions |
| `05_customer_features.py` | Customer features (one row per household) |
| `06_segmentation.py` | K-Means segmentation |
| `07_campaign_impact.py` | Campaign impact analysis (difference-in-differences) |

## Setup
1. Java 17, Python 3.11
2. `pip install -r requirements.txt`
3. Download the dataset from Kaggle into `data/raw/`
4. Run the scripts in order: 02 to 07
