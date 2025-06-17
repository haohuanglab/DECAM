# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 17:56:08 2022

@author: tianj
"""
import numpy as np
import torch.nn as nn
# Residual block class definition
class ResBlock(nn.Module):
    def __init__(self,in_ch,out_ch):
        super(ResBlock,self).__init__()
        self.conv1=nn.Conv2d(in_ch,out_ch,3,1,padding='same')
        self.relu=nn.ReLU(inplace=False)
    
    def forward(self,x):
        o1=self.conv1(x)
        o2=self.relu(o1)
        o3=self.conv1(o2)
        o4=self.relu(o3)+x
        
        return o4

# Generator model class, a resnet definition
Generator = nn.Sequential(
         # nn.Conv2d(64,64,3,1,1),
          nn.Conv2d(130,64,3,1,1),
          #nn.Conv2d(63,64,3,1,1),
          #nn.BatchNorm2d(64),
          nn.ReLU(),
          nn.Conv2d(64,64,3,1,1),
          #nn.BatchNorm2d(64),
          nn.ReLU(),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          ResBlock(64,64),
          nn.Conv2d(64,64,3,1,1),
          nn.ReLU(),
          nn.Conv2d(64,1,3,1,1),
          )


# Generator model class, a resnet definition
# Generator = nn.Sequential(
#           nn.Conv2d(130,130,3,1,1),
#           #nn.Conv2d(63,64,3,1,1),
#           #nn.BatchNorm2d(64),
#           nn.ReLU(),
#           nn.Conv2d(130,130,3,1,1),
#           #nn.BatchNorm2d(64),
#           nn.ReLU(),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           ResBlock(130,130),
#           nn.Conv2d(130,130,3,1,1),
#           nn.ReLU(),
#           nn.Conv2d(130,1,3,1,1),
#           )