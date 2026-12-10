# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 10:13:54 2026

@author: BIOELECTRO TESI
"""
from scipy.integrate import odeint
import numpy as np
import matplotlib.pyplot as plt 
def dYdx(Y,x):
    y1, y2 = Y
    return[2*y2+x, 
           2*y1+3*np.sin(x)]
# Valores de y1 y y2 en el tiempo 0
y1_0 = 0
y2_0 = 0

# Vector de la variable independiente 
x = np.linspace(0, 1, 100)

# Solución
sol = odeint(dYdx, (y1_0, y2_0), x)

# Separando variables. : todas las variables de la columna
y1 = sol[:, 0]
y2 = sol[:, 1]

# Gráfica
plt.plot(x, y1, label='y1')
plt.plot(x, y2, label='y2')
plt.xlabel("Tiempo")
plt.ylabel("Y")
plt.legend(loc='upper left')
plt.show()



