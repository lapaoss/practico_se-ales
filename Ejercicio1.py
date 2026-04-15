import numpy as np
import matplotlib.pyplot as plt


fs = 1000 
T = 2

t = np.linspace(0, T, T*fs)


x= np.sin(2*np.pi*40*t)   

frecuencias = np.fft.rfftfreq(len(x),d=1/fs)
x_fft=np.fft.rfft(x)


fig, axs=plt.subplots(2,1, figsize=(10, 4))

axs[0].plot(t,x, 'r-')
axs[0].set_title("Señal original ")
axs[1].plot(frecuencias,np.abs(x_fft)/fs, 'black')
axs[1].set_title("Especto de frecuencias")
axs[1].set_xlim(0,50)
axs[1].grid()
plt.tight_layout()
plt.show()
