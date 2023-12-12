import sys
import scipy.signal as sig
from tds_utils import predlin
import scipy.io.wavfile as wf
import matplotlib.pyplot as plt
import numpy as np
import os
sys.path.append('../')


audio_file = os.listdir('train_vocals')

for audio in audio_file:

    audio_path = os.path.join('train_vocals', audio)
    fs, y = wf.read(audio_path)

    # obtain frame s2
    s2 = y[0:240]
    # LPC order
    p = 12

    N = int(fs*0.03)    # length in samples
    h = sig.hamming(N)  # hamming window

    lpc_coefs = predlin(s2, p, h)
    print('Coeficientes LPC:', lpc_coefs)

    # Guardado de características
    n = audio.split('.')[0]
    print(n)
    np.save('lpc_' + str(n), lpc_coefs)

    # Gráfica de los coeficientes LPC
    plt.title(n)
    plt.show()
