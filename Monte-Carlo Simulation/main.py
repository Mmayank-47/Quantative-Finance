from numpy._core import shape_base
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import yfinance as yf

def get_data(stocks, start, end):
    stockData = yf.download(
        stocks,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )["Close"]

    returns = stockData.pct_change().dropna()
    meanReturns = returns.mean()
    covMatrix = returns.cov()
    return meanReturns, covMatrix

stockList = ["CBA", "BHP", "TLS", "NAB", "WBC", "STO"]
stocks = [stock + ".AX" for stock in stockList]
endDate = dt.datetime.now()
startDate = endDate - dt.timedelta(days=300)

meanReturns, covMatrix = get_data(stocks, startDate, endDate)


wieght = np.random.random(len(meanReturns))
wieght /= np.sum(wieght)

mc_sims = 1000
T = 10 #time frame in days
meanM = np.full(shape = (T, len(wieght)), fill_value=meanReturns)
meanM = meanM.T
portfoli0_sims = np.full(shape=(T, mc_sims), fill_value=0.0)
initialPortfolio = 10000
for m in range(0, mc_sims):
    Z = np.random.normal(size=(T, len(wieght)))
    L = np.linalg.cholesky(covMatrix)
    dailyReturns = meanM + np.inner(L, Z)
    portfoli0_sims[:,m] = np.cumprod(np.inner(wieght, dailyReturns.T)+1)*initialPortfolio

plt.plot(portfoli0_sims)
plt.ylabel('Portfolio Vslue ($)')
plt.xlabel('Days')
plt.title('MC simulation of a stock portfolio')
plt.show()