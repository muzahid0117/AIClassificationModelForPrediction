# -*- coding: utf-8 -*-
"""
Created on Sat Jun 20 19:24:59 2026

@author: Admin
"""

import pickle

import numpy as np

local_classifier = pickle.load(open('classifier.pickle', 'rb'))
local_scaler = pickle.load(open('sc.pickle', 'rb'))

pred = local_classifier.predict(local_scaler.transform(np.array([[40,50000]])))

print(pred)
