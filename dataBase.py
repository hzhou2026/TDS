import numpy as np

mfcc_dict = {'a': np.load('mfccs_a_p.npy'),
             'e': np.load('mfccs_e_p.npy'),
             'i': np.load('mfccs_i_p.npy'),
             'o': np.load('mfccs_o_p.npy'),
             'u': np.load('mfccs_u_p.npy')}

ldp_dict = {'a': None,
            'e': None,
            'i': None,
            'o': None,
            'u': None}
print('A: ')
print(mfcc_dict['a'])
print()
print('E: ')
print(mfcc_dict['e'])
print()
print('I: ')
print(mfcc_dict['i'])
print()
print('O: ')
print(mfcc_dict['o'])
print()
print('U: ')
print(mfcc_dict['u'])
