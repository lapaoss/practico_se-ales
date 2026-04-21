import numpy as np
import matplotlib.pyplot as plt

# Parámetros
Fs = 1000
T = 1
t = np.linspace(0, T, Fs, endpoint=False)

# Señal con ruido
f = 60
x = np.sin(2 * np.pi * f * t) + 0.5 * np.random.randn(len(t))

# FFT
X = np.fft.fft(x)
N = len(X)

frecuencias = np.fft.fftfreq(N, 1/Fs)

# Solo parte positiva
frecuencias = frecuencias[:N//2]
X_magnitud = (2/N) * np.abs(X[:N//2])

# Gráficas
plt.figure(figsize=(10,4))

# Señal en el tiempo
plt.subplot(1,2,1)
plt.plot(t, x)
plt.title("Señal con ruido (tiempo)")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.xlim(0, 0.1)

# FFT
plt.subplot(1,2,2)
plt.plot(frecuencias, X_magnitud)
plt.title("Espectro de Frecuencia")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 120)

plt.tight_layout()
plt.show()