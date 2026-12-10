# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 10:28:27 2026

@author: BIOELECTRO TESI
"""
from scipy.integrate import odeint
import numpy as np
import matplotlib.pyplot as plt 

def returns_dydt(y,t):
    dydt = -y*t+13
    return dydt
# Valor y en el tiempo 1
y0 = 0
# Valores del tiempo 0 a 5 
t = np.linspace(0,5,num=100)
# Solución de la ODE
y_result = odeint(returns_dydt,y0,t)
plt.plot(t,y_result)
plt.xlabel("Tiempo")
plt.ylabel("y")
plt.show()

