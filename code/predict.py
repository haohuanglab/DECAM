# -*- coding: utf-8 -*-
"""
Created on Fri Oct 21 12:34:47 2022

@author: tianj
"""
import numpy as np
import torch
import os
import generator
import dataset
from dataset import DECAMDataSet
from generator import Generator


patch_size=3
for subj in ['25Q']:
    for epoch_label in [40]:
        for s in np.arange(17,18,1):
            generator = Generator.to('cuda')
            save_path='D:/Projects/DECAM/learned_models/'
            generator.load_state_dict(torch.load(save_path+'generator_64ch_sd_refined_correctBRCNov2622_ep40.pt'))
            #generator.load_state_dict(torch.load(save_path+'generator_64ch_sd_refined_correctBRCNov1122_40.pt'))
            #network.load_state_dict(torch.load('C:/Users/tianj/Documents/Data/MGH_35_nii/mgh_1005/simpleCNN_model_mouse_dwi_ResBlocks_RMSE_scheduler_gamma0.1_corrrect_resblock_correct_model_Jun1922_500epochs.pt'))
            x_path='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/x_patches_'+subj+'_macaque_'+str(s)+'test_cortlabels_refined_single_channel_scale_to_train_patchsize3_stride1/'
            y_path='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/y_patches_'+subj+'_macaque_'+str(s)+'test_cortlabels_refined_single_channel_scale_to_train_patchsize3_stride1/'
            # x_path='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/x_patches_macaque_test_cortlabels_refined_patchsize3_stride1/'
            # y_path='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/y_patches_macaque_test_cortlabels_refined_patchsize3_stride1/'
            inputs=  os.listdir(x_path)
            targets=os.listdir(y_path)
            val_dataset=DECAMDataSet(inputs=inputs, targets=targets, inputs_root=x_path, targets_root=y_path, patch_size=patch_size, device='cuda')
            #generator.eval()    #  evaluation  mode
            valid_losses  =  []
            
            
            device='cuda'
            
            result=np.zeros([patch_size,patch_size,1,64516])#15876
            for i in np.arange(1,64516):
              x,y=val_dataset.load('x_'+str(i)+'.nii','y_'+str(i)+'.nii')
            
              input,  target  =  x.to(device),  y.to(device)    #  send  to  device  (GPU  or  CPU)
              #print(i)
              input=input[:,0:64,:,:].reshape(1,64,patch_size,patch_size)
              #input=input[:,:,:,:].reshape(1,64,patch_size,patch_size)
              target=target.reshape(1,1,patch_size,patch_size)
            
              with  torch.no_grad():
                      generator.eval() 
                      print(i)
                      out  =  generator(input)
                      #out=torch.nn.Sigmoid()(out)
                      result[:,:,:,i]=out.cpu().numpy().reshape(patch_size,patch_size,1)
            
            mdict={'YPred':result}#,'fa':np.reshape(label,[3,3,1, 64516])}
            file_name='D:\Projects\DECAM\predicted_results/SD_refined_'+subj+'_scale_to_train_single_channel_correctBRC2Nov2622_slice'+str(s)+'_ep'+str(epoch_label)+'.mat'
            import scipy.io as io
            io.savemat(file_name, mdict)
