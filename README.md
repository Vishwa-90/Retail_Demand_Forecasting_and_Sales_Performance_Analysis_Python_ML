# Retail Demand Forecasting & Sales Performance Analysis

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest%20%7C%20Ensemble-success.svg)](#machine-learning-model-demand-forecasting)
[![Data Analysis](https://img.shields.io/badge/Analysis-Exploratory%20%28EDA%29%20%7C%20Business%20Intelligence-orange.svg)](#project-objectives)

An end-to-end data science and predictive analytics framework designed to analyze historical retail transactions, diagnose supply chain bottlenecks (such as overstocking and stockouts), evaluate pricing and promotional effectiveness, and build robust machine learning models to forecast consumer demand. 

Utilizing a comprehensive dataset of **76,000 observations** across multiple store nodes and product segments, this project bridges the gap between raw retail data and executive-level decision-making.

---

## 📌 Executive Summary & Key Insights

* **The Core Bottleneck (Incompatible Inventory):** A staggering **86% of operational periods suffer from overstocking**, tying up significant working capital. Conversely, **13% of periods experience critical stockouts**, risking customer churn. Inventory levels have a weak, non-linear relationship with actual demand, indicating systemic replenishment inefficiencies.
* **The "Sweet Spot" for Promotions:** Promotional pricing maximizes profitability and volume at a **15% discount** (yielding an **18.1% revenue lift**). Deep discounts (20%+) trigger diminishing returns, eroding margins without driving additional transaction volume.
* **Dominant Performance Hubs:** The **Groceries** category is the structural anchor of the business—accounting for **40% of unit volume** and **37% of total sales revenue** (moving over 3.1 million units). Regionally, the **North** and **South/East** hubs lead overall volume, while store node **S003** is the top-performing location.
* **The Winning Forecaster:** An ensemble **Random Forest Regressor** achieved an **$R^2$ score of 0.86**, outperforming linear and single-tree baselines to capture complex seasonal spikes, regional trends, and promotional demand dynamics.

---

## 📂 Dataset Architecture

The underlying dataset comprises **76,000 retail observations** with 16 core variables spanning transaction details, store metrics, environmental indicators, and promotional tags.

| Feature | Data Type | Description |
| :--- | :--- | :--- |
| **Date** | Datetime | Transaction timestamp (normalized during cleaning) |
| **Store ID** | Categorical | Unique identifier for individual retail nodes (`S001` - `S005`) |
| **Product ID** | Categorical | Unique identifier for individual SKU inventory lines |
| **Category** | Categorical | Macro-level product grouping (*Groceries, Furniture, Electronics, Clothing, Toys*) |
| **Region** | Categorical | Geographic operating territory (*North, South, East, West*) |
| **Inventory Level** | Integer | On-hand stock volume at the time of transaction |
| **Units Sold** | Integer | Number of units successfully transacted |
| **Units Ordered** | Integer | Quantity ordered by the store/customer |
| **Price** | Float | Base product selling price |
| **Discount** | Float | Percentage markdown applied to the product |
| **Weather Condition** | Categorical | Meteorological conditions during the sales window |
| **Promotion** | Boolean | Binary indicator ($0$ = Inactive, $1$ = Active) |
| **Competitor Pricing** | Float | Comparable product price offered by local competitors |
| **Seasonality** | Categorical | Seasonal cyclical indicators |
| **Epidemic** | Boolean | Binary marker tracking localized public health incidents |
| **Demand** | Integer | **Target Variable**: Actual historical customer demand |

---

## 🛠️ Data Preprocessing & Pipeline Quality

To ensure robust modeling and unbiased exploratory analysis, we executed a rigorous pipeline:
1. **Missing Value Resolution:** Eliminated records containing incomplete key attributes to prevent distortion in target distributions.
2. **De-duplication:** Identified and purged redundant transactional logs to maintain observation independence.
3. **Temporal Standardization:** Normalized string-based date configurations into structured `datetime64` objects, facilitating smooth time-series aggregation.
4. **Outlier & Anomaly Scrubbing:** Audited numerical variables (such as sudden extreme demand values) to separate legitimate seasonal surges from collection noise.
5. **Data Type Consistency:** Asserted structural typing across all fields (converting categories, floats, and integer fields to memory-efficient representations).

---

## 📈 Detailed Analytical Deep Dive

### 1. Macro Demand Trends & Seasonality
* **Historical Inflection Points:** While long-term demand remains stable, a severe **36% drop in overall demand occurred in February 2023**, with volumes falling from a baseline of ~110 units in January 2023 to a low of 72 units.
* **Seasonality & Cycles:** Clear cyclical demand peaks emerge during the **Fourth Quarter (Q4) / Summer months**, contrasting with sharp historical troughs in **April 2022** and **February 2023**.
* **Category Dominance:** Product interest is heavily centralized. **Groceries** represents **40%** of total demand, followed by **Furniture (18%)**, with niche categories contributing minor volumes.
* **Geographic Variances:** The **South & East** regions are established high-volume strongholds. The **West** region lags behind, marking it as a prime target for market expansion.

### 2. Inventory Utilization & Warehouse Optimization
* **Supply-Demand Mismatch:** Correlation matrices reveal a weak, non-linear relationship between inventory levels and customer demand, visualizable as a scattered "dome" rather than a healthy, tight diagonal line. This proves that current replenishment cycles are detached from actual demand velocity.
* **Systemic Out-of-Stock/Overstock Dilemma:**
  * **Overstocking (86% of periods):** Severe surplus stock is concentrated at specific locations, notably **Store S002** and **Store S003**, needlessly locking up working capital and inflating storage overheads.
  * **Understocking (13% of periods):** Stockouts consistently interrupt high-velocity periods, resulting in unfulfilled demand and missed revenue windows.
* **Turnover Efficiency:** Measuring the Inventory Turnover Ratio (Demand / Inventory Level) highlighted exceptional operational efficiency within the **Electronics/West Region** (fast-moving, lean storage) but severe stagnation within **Furniture/East**, which requires immediate production throttling or markdown strategies.

### 3. Sales Performance Dynamics
* **Top Performers:** Store **S003** leads overall corporate performance, generating sales in excess of **6,000 units**.
* **Underperformers:** Store **S005** underperforms compared to other nodes, generating under **5,000 units** in sales.
* **Financial Contribution Split:** While unit velocities vary, **Groceries** anchors the financial structure of the business, accounting for **37%** of total revenue. **Furniture** and **Clothing** secure **24%** and **18%** of the financial split, respectively.

```
Category Revenue Contribution:
├── Groceries  ████████████████████ 37%
├── Furniture  █████████████ 24%
├── Clothing   ██████████ 18%
└── Others     ███████████ 21%
```

### 4. Pricing, Markdowns, and Elasticity
* **Price Elasticity:** The correlation between unit price and consumer demand is weakly negative (**-0.023**), suggesting that baseline price variations do not heavily suppress demand on their own.
* **Discount Threshold Mechanics:**
  * Sales volume scales linearly with markdowns up to a **15% discount**, but plateaus thereafter.
  * Minor markdowns (e.g., **5%**) compress total revenue by **5.7%** due to margin erosion without volume compensation.
  * Optimizing discounts at **15% yields a peak revenue lift of 18.1%** (reaching 6,970 rupees).
  * Margins are needlessly destroyed at 20%+ discounts without driving incremental volume.
* **Category Sensitivity:** Groceries show extreme sensitivity to active promotions. Conversely, niche segments show flat response rates, meaning discounts in those areas merely erode margins.

### 5. Competitor Impact Analysis
* **Market Insulation:** Local competitor price drops do not catastrophically impact our demand; demand stabilizes around a structural mean of **100 units** even when competitors lower prices, showcasing brand resilience.
* **Revenue Correlation:** When competitors price their products higher (moving from <50 to >250), our overall sales revenue experiences a sharp, positive upward trajectory (climbing up to 20,000 units). The highest variance and peak revenues (up to 70,000 units) occur when competitors price their inventory in the **100 to 200 range**, suggesting that as competitor prices rise, customers shift their high-value shopping to our stores.

---

## 🔮 Machine Learning Model (Demand Forecasting)

To shift the enterprise from reactive inventory management to proactive, predictive planning, we trained and benchmarked three machine learning algorithms to forecast consumer demand.

### Performance Benchmarking

| Machine Learning Model | $R^2$ Score (Variance Explained) | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.86** | **13.05** | **17.65** |
| **Linear Regression (Baseline)** | 0.75 | 17.41 | 23.37 |
| **Decision Tree Regressor** | 0.73 | 17.58 | 24.64 |

### Architectural Takeaways
* **Linear Regression:** Captures global baseline patterns but falls short when dealing with non-linear relationships, sudden promotional surges, or local seasonality.
* **Decision Tree Regressor:** Prone to overfitting on local training noise, leading to high validation error rates ($R^2$ of 0.73) and poor generalizability.
* **Random Forest Regressor (Champion Model):** By leveraging an ensemble of randomized decision trees, this model successfully controls variance, minimizes individual tree overfitting, and achieves an **$R^2$ of 0.86**—accurately forecasting complex promotional spikes and seasonal demand swings.

---

## 🚀 Key Recommendations for Stakeholders

1. **Implement Dynamic Reorder Points:** Ditch static replenishment. Use the Random Forest forecast model to dynamically adjust safety stock levels, resolving the overstocking epidemic (affecting 86% of periods) while mitigating stockout losses (13% of periods).
2. **Enforce Markdown Caps at 15%:** Restrict promotional discounts to a hard ceiling of 15% across all product lines to maximize volume lift while protecting margins from the diminishing returns observed at 20%+.
3. **Conduct Inter-Store Stock Transfers:** Relieve excess inventory bottlenecks at Store **S002** and **S003** by transferring stagnant categories (e.g., Furniture/East) to higher-turnover regions.
4. **Deploy Target-Specific Campaigns:** Focus active marketing budgets on **Groceries** and **Electronics** in the North and West regions where demand response metrics and inventory utilization are highest.

---

## 🔧 Technologies & Frameworks Used
* **Data Processing & Analytics:** `Python`, `pandas`, `NumPy`
* **Visualization:** `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn` (Linear Models, Ensemble Regressors, Tree Algorithms, Evaluation Metrics)
