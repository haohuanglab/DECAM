# -*- coding: utf-8 -*-
"""
Created on Thu Oct 20 19:39:19 2022

@author: tianj
"""
import torch 

def save_G_network(save_path,network, epoch_label):
    save_filename = save_path+'resnet_130ch_sd_refined_130ch64ch_ep'+str(epoch_label)+'.pt'
    torch.save(network.state_dict(), save_filename)
    
def save_D_network(save_path,network, epoch_label):
    save_filename = save_path+'discriminator_64ch_sd_refined_correctBRCNov2622_ep'+str(epoch_label)+'.pt'
    torch.save(network.state_dict(), save_filename)   