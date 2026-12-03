# \# Neumarkt Coupon Personalization (PySpark)

# 

# End-to-end PySpark project on real grocery retail data (dunnhumby - The Complete Journey:

# 2,500 households, 2.6M transactions, 30 marketing campaigns) for a fictional grocery chain "Neumarkt".

# 

# \*\*Business question:\*\* Which customers should receive which coupons, and do coupon campaigns actually increase spend?

# 

# \## Key findings

# 

# \*\*1. Four customer segments (K-Means on behavioural features)\*\*

# 

# | Segment | Households | Trip every | Avg. basket | Spend (2 yrs) | Campaigns received |

# |---|---|---|---|---|---|

# | Loyal Core | 31% | 5 days | $44 | $6,083 | 6.1 |

# | Frequent Top-up | 28% | 7 days | $20 | $2,239 | 2.7 |

# | Stock-up Bargain Hunters | 25% | 21 days | $40 | $1,569 | 1.0 |

# | Lapsing | 16% | 50 days | $20 | $368 | 0.1 |

# 

# The Loyal Core is 31% of households but about 63% of grocery revenue, and it received most campaigns.

# 

# \*\*2. Campaign impact: redemption is not the same as impact\*\*

# 

# \- A naive comparison suggests campaigns raised spend by $24-43 per household per week.

# &#x20; But targeted households already spent much more \*before\* the campaigns: this is selection bias.

# \- After correcting with a \*\*difference-in-differences\*\* design stratified by segment,

# &#x20; no significant increase in total grocery spend was found.

# \- Coupons were still actively redeemed (up to 25% of targeted Loyal Core households).

# 

# \*\*Conclusion:\*\* Coupons were actively redeemed, up to 25% in the Loyal Core, but after correcting

# for targeting bias I couldn't detect any increase in total grocery spend. This suggests the coupons

# mainly subsidised purchases customers would have made anyway. Because the campaigns weren't

# randomised, causality can't be proven either way.

# 

# \## Recommendations

# 1\. \*\*Random holdout group\*\* in every campaign, so impact can be measured cleanly (A/B test).

# 2\. \*\*Uplift-based targeting:\*\* target customers whose behaviour \*changes\* because of a coupon,

# &#x20;  not simply the best customers.

# 3\. \*\*Test reactivation coupons on Lapsing customers\*\*: they are almost never targeted today.

# 

# \## Limitations

# \- Campaigns were not randomised; DiD assumes parallel trends between treated and control households.

# \- Campaigns overlap in time, and households appear in several campaigns.

# \- 13 statistical tests were run; one result with p < 0.05 is consistent with chance (multiple testing).

# \- Only total spend was measured; coupons may still shift purchases between brands.

# 

# \## Pipeline

# | Script | Step |

# |---|---|

# | `02\_clean\_to\_parquet.py` | CSV to Parquet with explicit schemas (808 MB to 69 MB, -91%) |

# | `03\_check\_anomalies.py` | Investigate suspicious rows (coupon lines, free items, fuel) |

# | `04\_build\_silver.py` | Apply cleaning decisions: flag instead of delete |

# | `05\_customer\_features.py` | One row per household: frequency, basket, recency, promo and coupon behaviour (window functions, pivot) |

# | `06\_segmentation.py` | K-Means segmentation (Spark MLlib pipeline) |

# | `07\_campaign\_impact.py` | Difference-in-differences campaign analysis with Welch t-tests (broadcast range join) |

# 

# \## Tech stack

# PySpark 3.5 (Spark SQL, MLlib), Python, pandas, SciPy, Parquet

# 

# \## Setup

# 1\. Java 17, Python 3.11

# 2\. `pip install -r requirements.txt`

# 3\. Download the dataset from Kaggle ("dunnhumby - The Complete Journey") into `data/raw/`

# 4\. Run the scripts in order: 02 to 07

