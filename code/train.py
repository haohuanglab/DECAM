# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 17:50:32 2022

@author: tianj
"""
import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.optim as optim

import dataset
import generator
import initialize_weights
import losses
import save_networks
#import trainer
import setup_seed
import discriminator

from dataset import DECAMDataSet
from generator import ResBlock, Generator
from discriminator import Discriminator
from initialize_weights import InitializeWeights
from losses import MSELoss, MSELossCortical, DiscriminatorLoss, GeneratorLoss 
from save_networks import save_D_network,save_G_network
from trainer_resnet import Trainer
from setup_seed import setup_seed, seed_worker


for w1 in [1]: # only consider total MSE loss
    for seednum in [2]: # choose random seed 2
        for trials in [1]: # monitor reproducibility 
            for beta2 in [0.9999]:
                for patch_size in [3]:
                    for epochs in [40]:
                        setup_seed(seednum)
                        w2=1-w1
                        
                        # prepare dataset and dataloaders
                        x_path_train='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/x_patches_macaque_train_SD_cortlabels_refined_single_channel_patchsize3_stride3/'
                        y_path_train='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/y_patches_macaque_train_SD_cortlabels_refined_single_channel_patchsize3_stride3/'
            
                        x_path_val='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/x_patches_macaque_valid_SD_cortlabels_refined_single_channel_patchsize3_stride3/'
                        y_path_val='D:/Projects/DECAM/macaque_data/python_inputs_wcortmask/y_patches_macaque_valid_SD_cortlabels_refined_single_channel_patchsize3_stride3/'
            
                        inputs=  os.listdir(x_path_train)
                        targets=os.listdir(y_path_train)
                        inputs_list=[]
                        targets_list=[]
                        for  i  in  range(0,len(inputs)):
                                inputs_list.append(inputs[i])
                        for  i  in  range(0,len(targets)):
                                targets_list.append(targets[i])
                        train_dataset=DECAMDataSet(inputs=inputs, targets=targets, inputs_root=x_path_train, targets_root=y_path_train,patch_size=patch_size, device='cuda')
            
                        inputs=  os.listdir(x_path_val)
                        targets=os.listdir(y_path_val)
                        inputs_list=[]
                        targets_list=[]
                        for  i  in  range(0,len(inputs)):
                                inputs_list.append(inputs[i])
                        for  i  in  range(0,len(targets)):
                                targets_list.append(targets[i])
                         
                                
                        g = torch.Generator()
                        g.manual_seed(0)

                                
                        val_dataset=DECAMDataSet(inputs=inputs, targets=targets, inputs_root=x_path_val, targets_root=y_path_val, patch_size=patch_size,device='cuda')
            
                        train_loader=DataLoader(dataset=train_dataset,batch_size=128,shuffle=True,num_workers=0,worker_init_fn=seed_worker,generator=g)
                        val_loader=DataLoader(dataset=val_dataset,batch_size=128,shuffle=False,num_workers=0,worker_init_fn=seed_worker,generator=g)
                        
                        #define generator and discriminator
                        device='cuda'
                        save_path='D:/Projects/DECAM/learned_models/'
                        generator = Generator.to(device)
                       # generator.load_state_dict(torch.load(save_path+'generator_64ch_sd_refined_wrongBRCNov2322_single_channel_ep'+str(40)+'.pt'))
                        generator.apply(InitializeWeights)
                        discriminator = Discriminator(patch_size=patch_size).to(device)
                        #discriminator.load_state_dict(torch.load(save_path+'discriminator_64ch_sd_refined_wrongBRCNov2322_single_channel_ep'+str(40)+'.pt'))
                        discriminator.apply(InitializeWeights)
                        loss=MSELoss
            
                        # set learning rate and optimizer for generator and discriminator training
                        learning_rate = 0.0002
                        batch_size = 128
                        G_optimizer = optim.Adam(generator.parameters(), lr = learning_rate, betas=(0.5, beta2))
                        D_optimizer = optim.Adam(discriminator.parameters(), lr = learning_rate, betas=(0.5, beta2))
                        trainer = Trainer(
                                          device='cuda',
                                          generator=generator,
                                          discriminator=discriminator,
                                          G_optimizer=G_optimizer,
                                          D_optimizer=D_optimizer,
                                          training_DataLoader=train_loader,
                                          validation_DataLoader=val_loader,
                                          lr_scheduler=None,
                                          epochs=epochs,
                                          w1=1,
                                          w2=0,
                                          notebook=True,
                                          patch_size=patch_size,
                                          save_path='D:/Projects/DECAM/learned_models/')
                        
                        # train the network
                        training_losses, validation_losses, lr_rates = trainer.run_trainer()
