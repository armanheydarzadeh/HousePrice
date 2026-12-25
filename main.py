import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

df = pd.read_csv("1632300362534233.csv")
cdf = df[["Room" , "Price"]]

msk = np.random.rand(len(cdf)) < 0.8
train = cdf[msk]
test = cdf[~msk]

train_x = train["Room"].to_numpy(dtype=float)
train_y = train["Price"].to_numpy(dtype=float)


test_x = test["Room"].to_numpy(dtype=float)
test_y = test["Price"].to_numpy(dtype=float)


def exponential(x , a , b) :
    return a * np.exp(b * x)



popt , pcov = curve_fit(
    exponential , 
    train_x , 
    train_y , 
    p0 = [1 , 0.1]
)

a , b = popt
x_line = np.linspace(np.min(train_x), np.max(train_x),200)
y_line = exponential(x_line, a, b)

plt.scatter(train_x, train_y, color="red")
plt.plot(x_line, y_line, color="blue")

plt.scatter(train_x , train_y , color = "red")
plt.plot(x_line , y_line , color = "blue")
plt.xlabel("Room")
plt.ylabel("Price")
plt.show()





y_test_pred = exponential(test_x , a , b)
print("R2-score : %.2f" % r2_score(test_y , y_test_pred))








