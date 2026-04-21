import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Cargar audio
Fs, x = wavfile.read("audio.wav")

# Si es estéreo → un canal
if len(x.shape) > 1:
    x = x[:,0]

# Normalizar (opcional pero recomendable)
x = x / np.max(np.abs(x))

# Añadir ruido
ruido = 0.3 * np.random.randn(len(x))  # cambia 0.3 para más/menos ruido
x_ruido = x + ruido

# FFT señal original
X = np.fft.fft(x)
# FFT señal con ruido
Xr = np.fft.fft(x_ruido)

N = len(x)
frecuencias = np.fft.fftfreq(N, 1/Fs)

# Solo positivas
frecuencias = frecuencias[:N//2]
X_mag = (2/N) * np.abs(X[:N//2])
Xr_mag = (2/N) * np.abs(Xr[:N//2])

# Gráficas
plt.figure(figsize=(10,6))

plt.subplot(2,1,1)
plt.plot(frecuencias, X_mag)
plt.title("Espectro ORIGINAL")
plt.xlim(0, 5000)

plt.subplot(2,1,2)
plt.plot(frecuencias, Xr_mag)
plt.title("Espectro CON RUIDO")
plt.xlim(0, 5000)

plt.tight_layout()
plt.show()
