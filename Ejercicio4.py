import numpy as np
import matplotlib.pyplot as plt

# Parámetros (MAL muestreo a propósito)
Fs = 500   # frecuencia de muestreo
T = 1
t = np.linspace(0, T, Fs, endpoint=False)

# Señal
f1 = 250
f2 = 1000
x = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

# FFT
X = np.fft.fft(x)
N = len(X)

frecuencias = np.fft.fftfreq(N, 1/Fs)
frecuencias = frecuencias[:N//2]
X_magnitud = (2/N) * np.abs(X[:N//2])

# Gráfica
plt.plot(frecuencias, X_magnitud)
plt.title("FFT con Fs = 500 Hz (aliasing)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 300)

plt.grid()
plt.show()
