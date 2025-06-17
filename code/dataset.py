# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 17:48:30 2022

@author: tianj
"""

import nibabel as nib
import sys
import torch
import numpy as np


class  DECAMDataSet():
        def  __init__(self,
                      inputs:  list,
                      targets:  list,
                      inputs_root:  str,
                      targets_root:  str,
                      device:'cuda',
                      transform=None,
                      patch_size: int=0
                      ):


                self.inputs  =  inputs
                self.targets  =  targets
                self.device='cuda'
                self.inputs_root=inputs_root
                self.targets_root=targets_root
                self.transform  =  transform
                self.inputs_dtype  =  torch.float32
                self.targets_dtype  =  torch.float32
                self.patch_size=patch_size


        def  __len__(self):
                return  len(self.inputs)

                #  Load  input  and  target
        def  load(self,input_ID,target_ID):
                example_ni1  =  input_ID # input_ID is the filename of input
                x=  nib.load(self.inputs_root+example_ni1) 
                x=  x.get_fdata()
                x=x.reshape(self.patch_size,self.patch_size,64+66)
                #x=x.reshape(self.patch_size,self.patch_size,65)
                x=np.transpose(x,[2,0,1])
                
                example_ni12  =target_ID # target_ID is the filename of the target
                y=  nib.load(self.targets_root+example_ni12)
                y=  y.get_fdata()
                y=y.reshape(self.patch_size,self.patch_size)
    
                #  Typecasting
                x,  y  =  torch.from_numpy(x).type(torch.float32),  torch.from_numpy(y).type(torch.float32)
                x=x.unsqueeze(0)
                y=y.unsqueeze(0)

                x=x.to(self.device)
                y=y.to(self.device)
                
                x=x.cuda()
                y=y.cuda()

                return  x,y
        def  __getitem__(self, index:  int):
                #  Select  the  sample
                input_ID  =  self.inputs[index]
                target_ID  = input_ID.replace('x','y')

                x,y=self.load(input_ID,target_ID)
                return  x,y