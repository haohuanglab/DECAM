# -*- coding: utf-8 -*-
"""
Created on Fri Oct 21 12:26:17 2022

@author: tianj
"""

import torch.nn as nn
import torch

# Discriminator model class definition 
class Discriminator(nn.Module):
    def __init__(self,
                 patch_size: int):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # Block 1: 
            nn.Conv2d(1, 1, 3, 1, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=False),
            # Block 2: 
            nn.Conv2d(1, 1,3,1,1, bias=False),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(0.2, inplace=False),
            # Block 3: 
            nn.Conv2d(1, 1,3,1,1, bias=False),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(0.2, inplace=False),
            # Block 4: 
            nn.Conv2d(1, 1,3,1,1, bias=False),
            nn.BatchNorm2d(1),
            nn.LeakyReLU(0.2, inplace=False),
            # Block 5: 
            nn.Conv2d(1, 1, patch_size, 1, 0, bias=False),

            # Output: 1
        )
        self.patch_size=patch_size

    def forward(self, input):
        output = self.main(input)
        output = 1 / (1+torch.exp(-output))
        output[0] = 1
        output=torch.flatten(output)
        return output
    