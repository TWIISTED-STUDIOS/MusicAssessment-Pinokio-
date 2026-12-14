"""Offline inference for the Apache-2.0 g2p_en 2.1.0 English GRU checkpoint.

Only the NumPy arrays are loaded from the checksum-verified distribution.
No package code, pickles, network taggers or training corpus are needed.
"""
from functools import lru_cache
from io import BytesIO
import re
from zipfile import ZipFile
import numpy as np
from scipy.special import expit

SYMBOLS='''_ _ _ _ AA AA AA AE AE AE AH AH AH AO AO AO AW AW AW AY AY AY B CH D DH
EH EH EH ER ER ER EY EY EY F G HH IH IH IH IY IY IY JH K L M N NG OW OW OW OY OY OY
P R S SH T TH UH UH UH UW UW UW UW V W Y Z ZH'''.split()

@lru_cache(maxsize=1)
def load():
    from pipeline import weight
    with ZipFile(weight('english-g2p.whl')) as archive:
        with np.load(BytesIO(archive.read('g2p_en/checkpoint20.npz')),allow_pickle=False) as data:
            return dict(data)

@lru_cache(maxsize=4096)
def predict(word):
    if not re.fullmatch("[a-z]{2,32}",word):return None
    params=load()
    def advance(prefix,index,hidden):
        vector=params[prefix+'_emb'][index]
        def affine(name,x):
            return np.split(params[prefix+'_w_'+name]@x+params[prefix+'_b_'+name],3)
        r,z,n=affine('ih',vector)
        rh,zh,nh=affine('hh',hidden)
        mix=expit(z+zh)
        return mix*hidden+(1-mix)*np.tanh(n+expit(r+rh)*nh)
    h=np.zeros(params['enc_w_hh'].shape[1],dtype=np.float32)
    for key in [ord(ch)-ord('a')+3 for ch in word]+[2]:h=advance('enc',key,h)
    result=[]
    key=2
    for _ in range(24):
        h=advance('dec',key,h)
        key=int(np.argmax(params['fc_w']@h+params['fc_b']))
        if key==3:return ' '.join(result) or None
        if key<4:return None
        result.append(SYMBOLS[key])
    return None
