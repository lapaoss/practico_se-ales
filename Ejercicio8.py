import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# Cargar audio
Fs, x = wavfile.read("audio.wav")

# Si es estéreo → un canal
if len(x.shape) > 1:
    x = x[:,0]

# Normalizar
x = x / np.max(np.abs(x))

# FFT
X = np.fft.fft(x)
N = len(X)

frecuencias = np.fft.fftfreq(N, 1/Fs)

# Filtro pasa-bajo (ejemplo: cortar en 1000 Hz)
fc = 1000

# Crear máscara
filtro = np.abs(frecuencias) < fc

# Aplicar filtro
X_filtrado = X * filtro

# Señal filtrada (volver al tiempo)
x_filtrado = np.fft.ifft(X_filtrado)

# Magnitud para graficar
frecuencias_pos = frecuencias[:N//2]
X_mag = (2/N) * np.abs(X[:N//2])
Xf_mag = (2/N) * np.abs(X_filtrado[:N//2])

# Frecuencia dominante (después de filtrar)
indice_max = np.argmax(Xf_mag)
frecuencia_dominante = frecuencias_pos[indice_max]

print("Frecuencia dominante:", frecuencia_dominante, "Hz")

# Gráficas
plt.figure(figsize=(10,6))

plt.subplot(2,1,1)
plt.plot(frecuencias_pos, X_mag)
plt.title("Espectro ORIGINAL")
plt.xlim(0, 5000)

plt.subplot(2,1,2)
plt.plot(frecuencias_pos, Xf_mag)
plt.title("Espectro FILTRADO (pasa-bajo)")
plt.xlim(0, 5000)

plt.tight_layout()
plt.show()
