# Neumarkt Coupon Project (PySpark)
**Interactive demo:** https://huggingface.co/spaces/Areftawana3/Neumarkt-coupon-demo

In this project I analyse two years of grocery shopping data with PySpark. The question
behind it is one every retailer with a loyalty app has: which customers should get which
coupons, and do coupon campaigns actually make people spend more?

"Neumarkt" is a made-up name for the retailer. The data is real: the public
dunnhumby "The Complete Journey" dataset from Kaggle.

## The data

- 2,500 households over 711 days (about two years)
- 2.6 million receipt lines in 276,484 baskets, 92,000 products
- 30 marketing campaigns (types A, B and C), 7,208 campaign assignments to households
- 2,318 coupon redemptions
- 36.8 million rows of in-store display and flyer data

The data is not included in this repository. It has to be downloaded from Kaggle (see Setup).

## What I did

### 1. From CSV to Parquet

I read all eight CSV files with schemas I defined myself instead of letting Spark guess the
types, and saved them as Parquet. The total size went from 808 MB to 69 MB, and every later
step became much faster.

### 2. Cleaning: investigate first, then decide

The quality check showed about 33,000 suspicious transaction rows. Instead of deleting them,
I looked at what they were:

| What I found | Rows | Decision |
|---|---|---|
| Quantity 0 and price 0, but carrying $10,328 of coupon discounts | 14,399 | Kept and flagged. These are coupon lines, which matter for this project |
| Items with price 0 and retail discounts of $14,723 | 4,451 | Kept and flagged as free items (promotions) |
| Quantity 0 but a price above 0 | 67 | Removed as data errors |
| Fuel with quantities up to 89,638 (about 8% of all sales) | 29,489 | Kept but excluded from grocery features |
| Duplicate coupon rows | 5,164 | Removed |

If I had simply deleted all rows with quantity or price 0, I would have lost a quarter of
the coupon discounts in the data.

### 3. Customer features

I turned the receipt lines into one row per household (29 columns): number of trips, days
between trips (using a window function), average basket, recency, total spend, private
label share, share of items bought on promotion, coupon use and spend share per department.

### 4. Segmentation with K-Means

I clustered the households on their shopping behaviour (log-transformed and standardised).
The best silhouette score was at k = 2 (0.325), but two groups only separate heavy from
light shoppers. I chose k = 4 (silhouette 0.169) because four groups are still clear and
each can get its own coupon strategy. The low scores also show that shopping behaviour is
more of a continuum than a set of clearly separated groups.

| Segment | Households | Trip every | Avg. basket | Spend in 2 years | Campaigns received |
|---|---|---|---|---|---|
| Loyal Core | 31% | 5 days | $44 | $6,083 | 6.1 |
| Frequent Top-up | 28% | 7 days | $20 | $2,239 | 2.7 |
| Stock-up Bargain Hunters | 25% | 21 days | $40 | $1,569 | 1.0 |
| Lapsing | 16% | 50 days | $20 | $368 | 0.1 |

The Loyal Core is 31% of households but about 63% of grocery revenue. It also received by
far the most campaigns, while lapsing customers received almost none.

### 5. Did the campaigns work?

My first comparison looked very positive: during a campaign, targeted households spent
$24 to $43 more per week than other households. But they already spent much more before
the campaigns (for type A campaigns: $51.60 vs. $28.00 per week). The retailer had simply
picked its best customers.

So I compared the change in spend from before to during each campaign, between targeted and
non-targeted households in the same segment (difference-in-differences), and tested the
differences with Welch t-tests. This covered 63,612 household-campaign pairs.

### 6. Predicting who will redeem coupons

For every campaign a household received, I predicted whether it would redeem at least one
coupon. I only used data from before each campaign started, trained on the 22 earlier
campaigns and tested on the 8 later ones.

| Approach | ROC-AUC | Redeemers reached with 20% of the coupons |
|---|---|---|
| Highest spenders first (current practice) | 0.56 | 24% |
| Past redemptions first | 0.74 | 51% |
| Logistic regression | 0.83 | 63% |
| Gradient-boosted trees | 0.76 | 52% |

Ranking customers by spend is almost random for coupon redemption. Logistic regression
reached 63% of all redeemers with 20% of the coupons. The boosted trees did worse than the
simpler model, probably because the training data is small and the test campaigns are later
in time. The strongest signals were past coupon use, recent activity and how much of the
household's spend is on the products the campaign has coupons for.

This model predicts redemption, not extra spend. Combined with the result above, it is useful
for reaching coupon users, but finding customers whose spending actually changes would need
randomised campaign data.

Result: I could not find a significant increase in total grocery spend in any segment.
Coupons were redeemed (by about 25% of targeted Loyal Core households in type A campaigns,
and about 8% in types B and C), but redeeming a coupon is not the same as spending more.
It looks like the coupons were mostly used on purchases people would have made anyway.

One result had p = 0.024 (Frequent Top-up households in type B campaigns spent $2.45 less
per week). I don't trust it: I ran 13 tests, so one result like this can appear by chance,
and with a Bonferroni correction it is not significant. It also fits regression to the mean,
because the retailer picked households that were spending above their usual level.

## What I would recommend to the retailer

1. Keep a random holdout group in every campaign. Without it, the real effect of a campaign
   cannot be measured.
2. Target customers whose behaviour changes because of a coupon, not only the customers
   who already spend the most.
3. Test reactivation coupons on lapsing customers in a proper A/B test. They are almost never
   targeted today.

## Limitations

- The campaigns were not randomised. My method assumes that targeted and non-targeted
  households would have developed in the same way without the campaign.
- Campaigns overlap in time, so some households in the control group were in other campaigns.
- The same household appears in several campaigns, so the observations are not fully independent.
- I only measured total spend. Coupons could still move purchases between brands.

## Scripts

| Script | What it does |
|---|---|
| `01_explore.py` | First look at all eight tables |
| `02_clean_to_parquet.py` | CSV to Parquet with own schemas, quality report |
| `03_check_anomalies.py` | Investigates the suspicious rows |
| `04_build_silver.py` | Applies the cleaning decisions (flags instead of deletes) |
| `05_customer_features.py` | One row per household (window functions, pivot) |
| `06_segmentation.py` | K-Means segmentation with Spark MLlib |
| `07_campaign_impact.py` | Difference-in-differences analysis (broadcast range join, Welch t-tests) |
| `08_redemption_dataset.py` | One row per household and campaign, features only from before the campaign |
| `09_redemption_model.py` | Logistic regression and boosted trees, time-based test, comparison with baselines |

## What I learned

- Spark is lazy: nothing is computed until an action like `count()` or `write`. This changed
  how I structure my code, for example using `cache()` when a table is used several times.
- A broadcast join (sending the small campaign table to every worker) avoids shuffling
  millions of transactions.
- Spark uses 200 shuffle partitions by default. On one PC with small data that was wasteful,
  and setting it to 8 made the later scripts faster.
- Running Spark on Windows needs some setup: Java 17, the winutils files for Hadoop, and
  Python 3.11, because my default Python 3.14 is too new for Spark 3.5.

## Next steps

- A model that predicts which households will redeem coupons, using only data from before
  each campaign
- A stricter impact analysis that also compares households with similar spend before the campaign
- A small interactive demo of the segments and results

## Setup

1. Install Java 17 and Python 3.11
2. `pip install -r requirements.txt`
3. Download "dunnhumby - The Complete Journey" from Kaggle and unzip the CSV files into `data/raw/`
4. On Windows: put `winutils.exe` and `hadoop.dll` into `C:\hadoop\bin` and set `HADOOP_HOME=C:\hadoop`
5. Run the scripts in order: 02 to 07

Tools: PySpark 3.5 (Spark SQL, MLlib), Python, pandas, SciPy, Parquet
