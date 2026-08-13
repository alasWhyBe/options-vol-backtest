import pandas as pd

spy = pd.read_csv('s&p500_2010to2023_1500rows.csv')
vix = spy[['[QUOTE_DATE]', '[P_IV]']]

print(vix.head())