import librosa
import librosa.display
import IPython.display as ipd
import matplotlib.pyplot as plt
import numpy as np
import os

audio_file = os.listdir('train_vocals')

for audio in audio_file:
    audio_path = os.path.join('train_vocals', audio)
    signal, fs = librosa.load(audio_path)

    # Extract MFCCs
    mfccs = librosa.feature.mfcc(y=signal, n_mfcc=15, sr=fs)
    # print(mfccs)

    # Guardado de características
    n = audio.split('.')[0]
    # print(n)
    np.save('mfccs_' + str(n), mfccs)

    # visualize MFCCs
    plt.figure(figsize=(10, 5))
    librosa.display.specshow(mfccs, x_axis='time', sr=fs)
    plt.colorbar(format="%+2f")
    plt.title(n)
    plt.show()
