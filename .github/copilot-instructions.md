I need to make an ML project. I've multiple documentations saved in ./resources. Go through them and create ML models based on the information provided.

I do not need to run the ML project on my local machine. Just provide me with the code and instructions to run it on a cloud platform like Google Colab.

I need to make an industry level ML model on Google Colab. Write complete documentation. Import the dataset from google drive, study the data, clean the data, process the data, apply the alogrithms, train the model, test the model, display visualizations, etc. 

Dataset Information:
*sample dataset is attached

Title: Blinkit Daily Grocery Price and Discount Data

About
Provides daily price discount information for thousands of Grocery Stock Keeping Units (SKUs) available on the Indian instant delivery platform, Blinkit (previously known as Grofers). This price data is extracted from the main Blinkit website. It captures daily fluctuations in retail pricing, including both the original and discounted rates, which is essential for market analysis, competitive pricing strategies, and tracking retail trends within the fast-moving consumer goods (FMCG) sector in India.
Columns
Title: A description of the SKU, which serves as the item name. This column features a high number of unique values, nearing 2,500.
Price_discount: The specific discounted price offered for the product.
Price_Original: The standard original price before any discount is applied. Note that approximately 15% of records may have this value missing.
Details: Contains the unit of measure or other supplementary details related to the item.
Tag: Indicates the inventory status, specifically identifying when an item is marked as 'Out of Stock'.
Date: The date of data extraction.
Place: Identifies the specific city out of the five major locations where the data was collected.
Distribution
The data is collected at a daily level and is typically updated every week. It is structured in a tabular format, and the CSV file associated with this data is named blinkit_retail.csv, which is approximately 10.24 MB. The dataset spans approximately one week's worth of information, currently containing around 117,000 records.
Usage
Analysing real-time competitive pricing strategies across key Indian metropolitan areas.
Monitoring daily discount rates and price changes for a wide array of grocery products.
Tracking inventory availability ('Out of Stock' status) to understand supply chain dynamics.
Building predictive models focused on quick commerce pricing and sales.
Coverage
The geographical scope includes five major cities in India: Mumbai, Kolkata, Delhi, Chennai, and Bengaluru. The data focuses on daily pricing and inventory snapshots, covering 2354 distinct SKUs. The time range typically covers roughly one week of consecutive data collection dates.
License
CC0: Public Domain
Who Can Use It
Retail analysts and consultants studying daily price volatility and quick commerce market share.
Data scientists and machine learning engineers developing price optimisation algorithms.
Business intelligence professionals monitoring competitor pricing in major Indian urban markets.
Dataset Name Suggestions
Blinkit Daily Grocery Price and Discount Data
Indian Quick Commerce Retail Price Tracker
Major City Grocery Pricing (5 Cities)

Ask any questions if needed before actually start working on the ML model.

1. Primary Objective
    - Predict Price_discount (regression)
    - Predict discount percentage (regression)
    - Predict Out of Stock (classification)
    - Time-series forecasting (per-SKU / per-city)

2. Which file to use: data/blinkit_retail.csv
3. Evaluation metric: Use MAE for regression and F1 + ROC AUC for classification or whatever which is widely preferred by the industries.
4. Time split preference: Yes for forecasting/production.
5. Model families to include: Use preferred one if needed.
6. Compute limit: Use the highest provided limits by default.
7. Deliverable format: A colab notebook that includes all the codes as well as their neat documentations.
8. Productionization: Yes, make it able to produce.
9. EDA/visualization specifics: Use any what possible
10. Label availability & business context: Not sure about that
