import librosa
import librosa.display
import IPython.display as ipd
import matplotlib.pyplot as plt
import numpy as np
import dataBase

audio_file = 'i_p.wav'

signal, fs = librosa.load(audio_file)

# Extract MFCCs
mfccs = librosa.feature.mfcc(y=signal,n_mfcc=15, sr=fs)
print(mfccs)


# Guardado de características
np.save('mfccs', mfccs)

# visualize MFCCs
plt.figure(figsize=(10, 5))
librosa.display.specshow(mfccs, x_axis='time', sr=fs)
plt.colorbar(format="%+2f")
plt.show()
