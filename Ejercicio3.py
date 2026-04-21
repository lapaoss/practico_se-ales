import numpy as np
import matplotlib.pyplot as plt

# Parámetros
Fs = 1000
T = 1
t = np.linspace(0, T, Fs, endpoint=False)

# Señal
f1 = 50
f2 = 52
x = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

X = np.fft.fft(x)
N = len(X)

frecuencias = np.fft.fftfreq(N, 1/Fs)

frecuencias = frecuencias[:N//2]
X_magnitud = (2/N) * np.abs(X[:N//2])

X_filtrado = X.copy()

for i in range(len(frecuencias)):
    if abs(frecuencias[i] - 50) < 5:  # banda pequeña
        X_filtrado[i] = 0
        X_filtrado[-i] = 0  # simetría

# Señal filtrada (volver al tiempo)
x_filtrada = np.fft.ifft(X_filtrado)

# Gráficas
plt.figure(figsize=(12,6))

# Señal original
plt.subplot(2,2,1)
plt.plot(t, x)
plt.title("Señal original")
plt.xlim(0, 0.1)

# FFT original
plt.subplot(2,2,2)
plt.plot(frecuencias, X_magnitud)
plt.title("FFT original")
plt.xlim(0, 300)

# Señal filtrada
plt.subplot(2,2,3)
plt.plot(t, x_filtrada.real)
plt.title("Señal sin 50 Hz")
plt.xlim(0, 0.1)

# FFT filtrada
Xf = np.fft.fft(x_filtrada)
Xf = (2/N) * np.abs(Xf[:N//2])

plt.subplot(2,2,4)
plt.plot(frecuencias, Xf)
plt.title("FFT filtrada")
plt.xlim(0, 300)

plt.tight_layout()
plt.show()
