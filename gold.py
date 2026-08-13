from fredapi import Fred
from massive import RESTClient
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.formula.api import ols


fred = Fred(api_key='')  # FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
client = RESTClient(api_key='')  # Market data provider API key

gvz = fred.get_series('GVZCLS', observation_start='2010-01-01')
gvz = gvz.rename('GVZ').to_frame()
gvz.index = pd.to_datetime(gvz.index)

print(gvz)

aggs = client.get_aggs('GLD', 1, 'day', '2010-01-01', '2026-12-31', limit=50000)
gld = pd.DataFrame([{
    'date': pd.Timestamp(a.timestamp, unit='ms'),
    'close': a.close
} for a in aggs]).set_index('date')


gld['return'] = np.log(gld['close'] / gld['close'].shift(1))

# 22-day forward realized volatility, annualized
window = 22
gld['RV'] = (
    gld['return']
    .rolling(window)
    .std() * np.sqrt(252) * 100   # annualize and match GVZ scale (%)
)

gld['RV_forward'] = gld['RV'].shift(-window)

gld.index = pd.to_datetime(gld.index).normalize()
gvz.index = pd.to_datetime(gvz.index).normalize()

df = gvz.join(gld[['RV_forward']], how='inner').dropna()
df.columns = ['IV', 'RV']

# Volatility risk premium
df['VRP'] = df['IV'] - df['RV']
print(df.head())

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

df[['IV', 'RV']].plot(ax=axes[0], title='Gold Implied vs Realized Volatility')
axes[0].set_ylabel('Volatility (%)')

df['VRP'].plot(ax=axes[1], title='Volatility Risk Premium (IV - RV)', color='purple')
axes[1].axhline(0, color='black', linewidth=0.8, linestyle='--')
axes[1].set_ylabel('VRP (%)')

plt.tight_layout()
plt.show()

model = ols('RV ~ IV', data=df).fit()
print(model.summary())