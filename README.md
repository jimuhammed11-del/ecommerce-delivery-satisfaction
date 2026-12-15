# Late Deliveries and Customer Satisfaction in E-Commerce (Olist)

Code for the paper by Muhammed Muneer Jimoh and Joshua Olugbenga Fatogun.

## Data
Download the Olist dataset from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip all CSV files into `data/olist/`.
The data are not redistributed here; please obtain them from the original source under its licence.

## Run
```
pip install -r requirements.txt
cd code
python run_olist.py --data ../data/olist --out ../results
```
All tables (CSV) and figures (PNG) used in the paper are written to `results/`. A fixed random seed is used.

## Files
- `code/run_olist.py` – full analysis
- `code/common_stats.py` – weighted logit and OLS with robust / clustered standard errors
- `results/` – outputs (created when the script runs)
