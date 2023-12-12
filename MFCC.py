import librosa
import librosa.display
import IPython.display as ipd
import matplotlib.pyplot as plt
from functools import reduce
import numpy as np
import os

audio_file_train = os.listdir('train_vocals')  # Pensar en meter mas de cinco vocales
audio_file_test = os.listdir('test_vocals')  # Audios grabados con nuestras voces


# Train
def mfcc_train():
    mffc_train = []
    vocals_train = []

    for audio in audio_file_train:
        audio_path = os.path.join('train_vocals', audio)
        signal, fs = librosa.load(audio_path)

        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=signal, n_mfcc=15, sr=fs)
        for i in mfccs:
            mel_numpy = reduce(lambda x, y: x + y, [i]) / len(i)
            mel = mel_numpy.tolist()

        # Guardado de características
        # n = audio.split('.')[0]
        # # print(n)
        # np.save('mfccs_' + str(n), mel)
        mffc_train.append(mel)

        # Guardado de etiquetas
        vocal = audio.split('_')[0]
        if vocal == 'A' or vocal == 'a':
            vocals_train.append(['a'])
        if vocal == 'E' or vocal == 'e':
            vocals_train.append(['e'])
        if vocal == 'I' or vocal == 'i':
            vocals_train.append(['i'])
        if vocal == 'O' or vocal == 'o':
            vocals_train.append(['o'])
        if vocal == 'U' or vocal == 'u':
            vocals_train.append(['u'])

        # visualize MFCCs
        # plt.figure(figsize=(10, 5))
        # librosa.display.specshow(mfccs, x_axis='time', sr=fs)
        # plt.colorbar(format="%+2f")
        # plt.title(vocal)
        # plt.show()

    mffc_train = np.array(mffc_train).reshape(-1, 1)
    vocals_train = np.array(vocals_train).reshape(-1, 1)

    return mffc_train, vocals_train


# Test
def mfcc_test():
    mfcc_test = []
    vocals_test = []

    for audio in audio_file_test:
        audio_path = os.path.join('test_vocals', audio)
        signal, fs = librosa.load(audio_path)

        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=signal, n_mfcc=1, sr=fs)
        for i in mfccs:
            mel_numpy = reduce(lambda x, y: x + y, [i]) / len(i)
            mel = mel_numpy.tolist()

            # Guardado de características
            # n = audio.split('.')[0]
            # # print(n)
            # np.save('mfccs_' + str(n), mel)
            mfcc_test.append(mel)

            # Guardado de etiquetas
            vocal = audio.split('_')[0]
            if vocal == 'A' or vocal == 'a':
                vocals_test.append(['a'])
            if vocal == 'E' or vocal == 'e':
                vocals_test.append(['e'])
            if vocal == 'I' or vocal == 'i':
                vocals_test.append(['i'])
            if vocal == 'O' or vocal == 'o':
                vocals_test.append(['o'])
            if vocal == 'U' or vocal == 'u':
                vocals_test.append(['u'])

        mfcc_test = np.array(mfcc_test).reshape(-1, 1)
        vocals_test = np.array(vocals_test).reshape(-1, 1)

        return mfcc_test, vocals_test
