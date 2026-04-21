import numpy as np
import matplotlib.pyplot as plt

# Parámetros
Fs = 1000
T = 1
t = np.linspace(0, T, Fs, endpoint=False)  # 🔥 correcto

# Señal
f = 40
x = np.sin(2 * np.pi * f * t)

# FFT
X = np.fft.fft(x)
N = len(X)

# Frecuencias
frecuencias = np.fft.fftfreq(N, 1/Fs)

# Solo parte positiva
frecuencias = frecuencias[:N//2]
X_magnitud = (2/N) * np.abs(X[:N//2])  # 🔥 bien escalado

# Gráficas
plt.figure(figsize=(10,4))

# Señal en el tiempo
plt.subplot(1,2,1)
plt.plot(t, x)
plt.title("Señal en el tiempo")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.xlim(0, 0.1)  # 🔥 para ver la onda bien

# FFT
plt.subplot(1,2,2)
plt.plot(frecuencias, X_magnitud)
plt.title("Espectro de Frecuencia (FFT)")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 100)  # 🔥 como querías

plt.tight_layout()
plt.show()
