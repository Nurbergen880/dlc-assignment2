# DLC Assignment 2

Python 3.12. Install: `pip install -r requirements.txt`

Put these files in `data/`:
- PhiUSIIL_Phishing_URL_Dataset.csv
- Event_traces.csv
- anomaly_label.csv
- HDFS_log_templates.csv (in the Loghub zip it is named HDFS.log_templates.csv: rename it)

Create empty folder `outputs/` if it is missing. Run in order:
1. 01_urls_baseline.ipynb
2. 02_char_cnn.ipynb
3. 03_redteam.ipynb
4. 04_hdfs_rnn.ipynb
5. 05_handover.ipynb

Score new data: `python predict.py input.csv output.csv` (column `url` or `events`).
Only load model files you trust (.joblib files can execute code).
