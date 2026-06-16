# -*- coding: utf-8 -*-
"""
Created on Sun Feb 22 14:35:20 2026

@author: AndresS
"""

import numpy as np
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Cambiar al directorio de trabajo deseado
os.chdir(r'C:\Users\AndresS\OneDrive - Universidad San Francisco de Quito\MASTER BIG DATA\9 Minería de datos y modelización predictiva - Juana María Alonso')
Ipac = pd.read_excel('IPAC_original.xlsx')
# Ipac = Ipac.drop(range(0, 84))
Ipac = Ipac.loc[84:] # Le digo que coja los valores desde el 83 del index al final
 
# Limpieza de fecha e indexar fecha
Ipac['Fecha'] = Ipac['Fecha'].str.replace('M', '-').str.strip() 
Ipac['Fecha'] = pd.to_datetime(Ipac['Fecha'], format='%Y-%m')
Ipac = Ipac.set_index('Fecha')

# Revisar toda la columna Tarifa normal
Ipac['Tarifa normal'] = Ipac['Tarifa normal'].astype(str)
Ipac['Tarifa normal'] = (Ipac['Tarifa normal']
                         .str.replace(',', '.')
                         .str.strip())
#Ipac['Tarifa normal'] = Ipac['Tarifa normal'].astype(float) 
no_nume = Ipac[pd.to_numeric(Ipac['Tarifa normal'], errors='coerce').isna()]
# Transformar la columna a float e imputar el valor faltante
Ipac['Tarifa normal'] = pd.to_numeric(Ipac['Tarifa normal'], errors='coerce')
# Realizar la interpolación lineal 
#Ipac['Tarifa normal'] = Ipac['Tarifa normal'].interpolate(method = 'linear')
#Ipac['Tarifa normal'] = np.round(Ipac['Tarifa normal'], decimals = 2) 
# Realizar la interpolación de tiempo 
Ipac['Tarifa normal'] = Ipac['Tarifa normal'].interpolate(method = 'time')


# Grafico de la serie temporal completa
Ipac.plot(); plt.title('Indice de precios de campings'); plt.xlabel('Fecha'); plt.ylabel('Tarifa Normal')
plt.show()

# Descomposición multiplicativa porque los valores son positivos
from statsmodels.tsa.seasonal import seasonal_decompose
Mult_decomposition = seasonal_decompose(Ipac, model='multiplicative', period=12)
#Representamos gráficamente las componentes.
plt.rc("figure", figsize=(16, 12))
plt.rc("font", size=13)
fig = Mult_decomposition.plot()


# Particion de los datos en train y test 
# Debo dividir el conjunto manual mente porque deben estar seguidas para poder hacer predicciones
train = Ipac[:180] 
test = Ipac[180:]

# Hago el grafico de la tarifa de campings de train y test
plt.figure(figsize =(12,  8)); plt.plot(train, label='Train', color='gray')
plt.plot(test, label='Test', color='blue'); plt.legend(); plt.xlabel('Fecha')
plt.ylabel('Tarifa normal');plt.show()

# Importo la libreria para la predicción temporal 
from statsmodels.tsa.api import ExponentialSmoothing, SimpleExpSmoothing, Holt

###################################################################################################
# Aplicar suavizado exponencial simple 
# Le doy los datos de entrenamiento y le digo que estime los valores iniciales apartir de los datos
model = SimpleExpSmoothing(train, initialization_method="estimated").fit()
# Que calcule 5 observaciones luego de terminar todos los datos del fichero train
fcast = model.forecast(12)
print(model.params_formatted)

# Representamos los valores observados y los suavizados con la predicción para 5 años
plt.figure(figsize=(12, 8))
# Serie original
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(model.fittedvalues, label='Suavizado', color='green')
plt.plot(fcast, color='red', label = 'Predicción')
plt.xlabel('Años')
plt.ylabel('Tarifa Normal')
plt.title('Suavizado simple')
plt.legend()
plt.show()
###################################################################################################

###################################################################################################
# MODELO DOBLE DE HOLT
model1 = Holt(train, initialization_method = "estimated").fit()
fcast1 = model1.forecast(12)
print(model.params_formatted)

# Representamos los valores observados y los suavizados con la predicción DOBLE HOLT
plt.figure(figsize=(12, 8))
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(model1.fittedvalues, label='suavizado', color='green')
plt.plot(fcast1,color='red', label = 'Predicción' )
plt.xlabel('Año')
plt.ylabel('Tarifa Normal')
plt.title('Suavizado Holt')
plt.legend()
plt.show()
###################################################################################################


###################################################################################################
# Método de tendencia amortiguada, Es la de Hold pero con un factor adicional 
model2 = Holt(train, damped_trend = True, initialization_method="estimated").fit()
fcast2 = model2.forecast(12)
print(model2.params_formatted)
###################################################################################################

###################################################################################################
# Método HOLT - WINTERS
model3 = ExponentialSmoothing(train, seasonal_periods = 12, trend = 'multiplicative', 
              seasonal = 'multiplicative', initialization_method="estimated").fit()
fcast3 = model3.forecast(12)
print(model3.params_formatted)

plt.figure(figsize=(12, 8))
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(model3.fittedvalues, label='suavizado', color='green')
plt.plot(fcast3,color='red', label = 'Predicción' )
plt.xlabel('Año')
plt.ylabel('Tarifa Normal')
plt.title('Holt Winter Multiplicativo')
plt.legend()
plt.show()
###################################################################################################


#Representacion grafica de todos los modelos 
plt.figure(figsize=(12, 8))
plt.plot(Ipac, label='Datos', color='gray')
plt.plot(fcast, label='SES', color='red')
plt.plot(fcast1, label='Holt', color='blue')
plt.plot(fcast2,label="Damped",color='green')
plt.plot(fcast3,label="Holt-Winters",color='orange')
plt.xlabel('Año')
plt.ylabel('Tarifa Normal')
plt.title('Comparativa suavizados')
plt.legend()
plt.show()


# Organizo los parametros obtenidos en una tabla importando el modulo tabulate
from tabulate import tabulate
# Encabezados de la tabla
headers = ['Name', 'Param', 'Value', 'Optimized']
# Imprimir la tabla con formato
table_str = tabulate(model3.params_formatted, headers, tablefmt='fancy_grid')
# Mostrar la tabla formateada
print(table_str)


# Revisar si la serie es estacionaria o no  
# Usar el UNIT ROOT TEST
# H0: Non-Stationary 
from statsmodels.tsa.stattools import adfuller
adf_test = adfuller(train)
print(f'p-value: {adf_test[1]}')

# Gráfico de los correlogramas para la serie de Tarifa Normal
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
##### Graficos de funcion de autocorrelacion simple y autocorrelacion parcial 
# Crear subgráficos para ACF y PACF
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
# Graficar la función de autocorrelación (ACF)
plot_acf(train, lags=20, ax=ax1)      #es autocorrelacion simples
ax1.set_title('Función de Autocorrelación (ACF) de  tarifa normal')
# Graficar la función de autocorrelación parcial (PACF)
plot_pacf(train, lags=20, ax=ax2)   #es autocorrelacion parcial
ax2.set_title('Función de Autocorrelación Parcial (PACF) de  tarifa normal')
# Ajustar el diseño para evitar solapamientos
plt.tight_layout()
# Mostrar los subgráficos
plt.show()

# Diferenciar la serie para que tenga comportamiento estacional
diferencias = train.diff(12)
plt.figure(figsize=(12, 6))
plt.plot(diferencias)
plt.title('Serie con Diferenciacion estacional')
plt.xlabel('Fecha')
plt.ylabel('Tarifa Normal')
plt.show()

# Eliminar los valores faltantes y crear de nuevo el ACF y PACF
# Calculamos las autocorrelaciones simples de la serie diferenciada
diferencias = diferencias.dropna()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
plot_acf(diferencias, lags=30, ax=ax1)
ax1.set_title('Función de Autocorrelación (ACF) en la serie diferenciada ')
plot_pacf(diferencias, lags=30, ax=ax2)
ax2.set_title('Función de Autocorrelación Parcial (PACF) en la serie diferenciada')
plt.tight_layout()
plt.show()

# Ajustar el modelo ARIMA estacional (1,0,0)(0,1,1)
# Parte regular los ordenes son menores de 3 
# Parte estacional: Ordenes menores que 1 
# p = 1 por el 1 de la PACF (el valor de hoy depende del mes pasdo)
# D = 1 porque hicimos una diferenciacion estacional 
# Q = 1 por el 12 de la PACF 
modelo_arima = sm.tsa.ARIMA(train, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12))
results_arima = modelo_arima.fit()
# Obtener un resumen del modelo
print(results_arima.summary())
# Analizar si los errores estan correlacionados RESIDUOS DEL MODELO
results_arima.plot_diagnostics(figsize = (12,8)) ; plt.show()

# Ajustar el SEGUNDNO MODELO ARIMA estacional (1,0,0)(0,1,1)
# Parte regular los ordenes son menores de 3 
# Parte estacional: Ordenes menores que 1 
# p = 1 por el 1 de la PACF (el valor de hoy depende del mes pasdo)
# d = 1 diferenciación regular. 
# D = 1 porque hicimos una diferenciacion estacional 
# Q = 1 por el 12 de la PACF 
modelo_arima_2 = sm.tsa.ARIMA(train, order=(1, 1, 0), seasonal_order=(0, 1, 1, 12))
results_arima_2 = modelo_arima_2.fit()
# Obtener un resumen del modelo
print(results_arima_2.summary())
# Analizar si los errores estan correlacionados RESIDUOS DEL MODELO
results_arima_2.plot_diagnostics(figsize = (12,8)) ; plt.show()

# Prediciones con el modelo Arima 2
prediciones = results_arima_2.get_forecast(steps = 12)
predi_test = prediciones.predicted_mean
print(predi_test)

# Ajuste automático del modelo ARIMA
import pmdarima as pm
# Primer modelo autoarima
modelo_auto = pm.auto_arima(train, 
                            start_p = 1, 
                            start_q = 1,
                            max_p = 3,
                            max_q = 3, 
                            m = 12, 
                            start_P = 0,
                            seasonal = True,
                            d = 0, 
                            D = 1, 
                            trace = True, 
                            error_action = 'ignore',
                            supress_warnings = True,
                            stepwise = True 
                            )
print(modelo_auto.summary())

# Segundo modelo autoarima
modelo_auto_2 = pm.auto_arima(train, 
                            start_p = 1, 
                            start_q = 1,
                            max_p = 3,
                            max_q = 3, 
                            m = 12, 
                            start_P = 0,
                            seasonal = True,
                            d = 1, 
                            D = 1, 
                            trace = True, 
                            error_action = 'ignore',
                            supress_warnings = True,
                            stepwise = True 
                            )
print(modelo_auto_2.summary()) 

# Mejor modelo manual
best_model_manual = sm.tsa.ARIMA(train, order=(1, 1, 0), 
                                 seasonal_order=(0, 1, 1, 12))
results_best_manual = best_model_manual.fit()
# Obtener un resumen del modelo
print(results_best_manual.summary())
# Analizar si los errores estan correlacionados RESIDUOS DEL MODELO
results_best_manual.plot_diagnostics(figsize = (12,8)) ; plt.show()
#Predicciones arima manual 
prediciones_manual = results_best_manual.get_forecast(steps = 12)
# Grafico del arima manual
plt.figure(figsize=(12, 8))
# Serie original
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(prediciones_manual.predicted_mean, color='red', label = 'Predicción Manual')
plt.xlabel('Años')
plt.ylabel('Tarifa Normal')
plt.title('Modelo Arima Manual')
plt.legend()
plt.show()

# Mejor modelo automatico 
best_model_auto = sm.tsa.ARIMA(train, order=(1, 1, 1), 
                                 seasonal_order=(0, 1, 1, 12))
results_best_auto = best_model_auto.fit()
# Obtener un resumen del modelo
print(results_best_auto.summary())
# Analizar si los errores estan correlacionados RESIDUOS DEL MODELO
results_best_auto.plot_diagnostics(figsize = (12,8)) ; plt.show()
# Prediciones
prediciones_auto = results_best_auto.get_forecast(steps = 12)
prediciones_auto_test = prediciones_auto.predicted_mean
print(prediciones_auto_test)

# VALORES AUTOARIMA y test JUNROS
predicion_y_test = pd.concat([prediciones_auto_test, test], axis =1)
predicion_y_test.columns = ['Predict AutoArima', 'Tarifa normal Real']

# GRAFICO PREDICCIONES AUTOARIMA
plt.figure(figsize=(12, 8))
# Serie original
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(prediciones_auto.predicted_mean, color='green', label = 'Predicción Autoarima')
plt.xlabel('Años')
plt.ylabel('Tarifa Normal')
plt.title('Modelo Ganador - Autoarima')
plt.legend()
plt.show()

# INTERVALOS DE CONFIANZA
intervalos_confianza = prediciones.conf_int()
plt.figure(figsize=(12, 8))
plt.plot(intervalos_confianza['lower Tarifa normal'], label='UCL', color='gray')
plt.plot(intervalos_confianza['upper Tarifa normal'], label='LCL', color='gray')
plt.plot(prediciones_auto_test, label='Predicciones', color='blue')
plt.plot(test, label='Test', color='orange')
plt.xlabel('Años')
plt.ylabel('Tarifa Normal')
plt.title('Intervalo de confianza Modelo Ganador - Autoarima')
plt.legend()
plt.show()


# Comparacion de predicciones
predicion_y_test.columns = ['Predict AutoArima', 'Tarifa normal Real']
fcast3 = pd.DataFrame(fcast3)
fcast3.columns = ['Holt-Winters']
predicion_finales= pd.concat([predicion_y_test, fcast3], axis =1)

# GRAFICO Mejores modelos
plt.figure(figsize=(12, 8))
# Serie original
plt.plot(train, label='Datos_train', color='gray')
plt.plot(test, label='Datos_test', color='blue')
plt.plot(prediciones_auto.predicted_mean, color='purple', label = 'Predicción Autoarima')
plt.plot(fcast3,color='orange', label = 'Predicción Holt -Winters' )
plt.xlabel('Años')
plt.ylabel('Tarifa Normal')
plt.title('Comparacion modelos')
plt.legend()
plt.show()











