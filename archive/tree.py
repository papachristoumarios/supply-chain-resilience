import numpy as np
import matplotlib.pyplot as plt

m = 2
n = 1
D = 100
I = 1000
eps = 0.1

I_range = 1 + np.arange(I)

x = (1 - (1 - 1 / I_range)**(1 / ((1 - eps) * I_range)))**(1/n)
plt.plot(I_range, x)

plt.show()