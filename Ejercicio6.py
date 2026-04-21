import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Cargar audio
Fs, x = wavfile.read("audio.wav")

# Si es estéreo, tomar un solo canal
if len(x.shape) > 1:
    x = x[:,0]

# FFT
X = np.fft.fft(x)
N = len(X)

frecuencias = np.fft.fftfreq(N, 1/Fs)

# Solo positivas
frecuencias = frecuencias[:N//2]
X_magnitud = (2/N) * np.abs(X[:N//2])

# Encontrar frecuencia dominante
indice_max = np.argmax(X_magnitud)
frecuencia_dominante = frecuencias[indice_max]

print("Frecuencia dominante:", frecuencia_dominante, "Hz")

# Gráfica
plt.plot(frecuencias, X_magnitud)
plt.title("Espectro de frecuencia del audio")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Magnitud")
plt.xlim(0, 5000)
plt.grid()
plt.show()