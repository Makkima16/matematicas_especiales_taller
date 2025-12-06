import numpy as np
import matplotlib.pyplot as plt

# punto (a)

N = 4000
t = np.linspace(-5, 5, N)
dt = t[1] - t[0]

f = np.where((t >= 0) & (t < 2), t, 0)

plt.figure(figsize=(7,4))
plt.plot(t, f, label="f(t)")
plt.title("Función f(t)")
plt.xlabel("t")
plt.ylabel("f(t)")
plt.grid()
plt.show()


# punto (b)

F_num = np.fft.fftshift(np.fft.fft(f)) * dt   
freq = np.fft.fftshift(np.fft.fftfreq(N, d=dt))
omega = 2*np.pi*freq   


# punto (c), graficar

plt.figure(figsize=(7,4))
plt.plot(omega, np.abs(F_num))
plt.title("Transformada de Fourier numérica |F(ω)|")
plt.xlabel("ω")
plt.ylabel("|F(ω)|")
plt.grid()
plt.show()




# punto (d) 

def F_analitica(w):
    w = np.where(w == 0, 1e-12, w)  
    return (2*np.exp(-2j*w)/(1j*w)) + (np.exp(-2j*w) - 1)/w**2

F_exact = F_analitica(omega)

plt.figure(figsize=(8,4))
plt.plot(omega, np.abs(F_num), label="Numérica", alpha=0.8)
plt.plot(omega, np.abs(F_exact), '--', label="Analítica", linewidth=2)
plt.title("Comparación entre FFT numérica y solución analítica")
plt.xlabel("ω")
plt.ylabel("|F(ω)|")
plt.grid()
plt.legend()
plt.show()
