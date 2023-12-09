#%matplotlib notebook
import sys
import scipy.signal as sig
sys.path.append('../')
from tds_utils_22 import *
import scipy.io.wavfile as wf
from tds_utils import predlin

filename = 'i_p.wav'

fs,y = wf.read(filename)

#obtain frame s2
s2 = y[0:240]
#set LPC order
p = 2

N = int(fs*0.03) #length in samples
h = sig.hamming(N) #hamming window
# print(s2)
# print(h)
# print(N)
predlin(s2,p,h)
