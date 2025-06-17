# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 18:03:10 2022

@author: tianj
"""
import torch.nn as nn
# initialize orthogonal weights
def InitializeWeights(m):
  if isinstance(m, nn.Conv2d):
      #nn.init.orthogonal_(m.weight.data)
      nn.init.xavier_uniform_(m.weight.data)
      if m.bias is not None:
          nn.init.constant_(m.bias.data, 0)
  elif isinstance(m, nn.BatchNorm2d):
      nn.init.constant_(m.weight.data, 1)
      nn.init.constant_(m.bias.data, 0)
  elif isinstance(m, nn.Linear):
      nn.init.kaiming_uniform_(m.weight.data)
      nn.init.constant_(m.bias.data, 0)