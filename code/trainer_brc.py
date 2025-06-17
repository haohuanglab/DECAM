# -*- coding: utf-8 -*-
"""
Created on Mon Oct 31 09:05:53 2022

@author: tianj
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Oct 20 19:39:51 2022

@author: tianj
"""

import torch.nn as nn
import numpy as np

import save_networks
import torch
import tqdm
import losses
from save_networks import save_G_network, save_D_network
from losses import MSELoss, MSELossCortical, DiscriminatorLoss, GeneratorLoss, cal_gradient_penalty

class Trainer:
    def __init__(self,
                 generator: torch.nn.Module,
                 discriminator:torch.nn.Module,
                 device: torch.device,
                 G_optimizer: torch.optim.Optimizer,
                 D_optimizer: torch.optim.Optimizer,
                 training_DataLoader: torch.utils.data.Dataset,
                 validation_DataLoader: torch.utils.data.Dataset,
                 lr_scheduler: torch.optim.lr_scheduler = None,
                 epochs: int = 4,
                 epoch: int = 0,
                 w1: float=0,
                 w2: float=0,
                 notebook: bool = True,
                 patch_size: int=0,
                 save_path: str='path'):

        self.generator = generator
        self.discriminator=discriminator
        self.G_optimizer = G_optimizer
        self.D_optimizer = D_optimizer
        self.lr_scheduler = lr_scheduler
        self.training_DataLoader = training_DataLoader
        self.validation_DataLoader = validation_DataLoader
        self.device = device
        self.epochs = epochs
        self.epoch = epoch
        self.notebook = notebook
        self.w1=w1 # weight for whole brain MSE
        self.w2=w2 # weight for cortical loss

        self.training_loss = []
        self.validation_loss = []
        self.learning_rate = []
        self.patch_size=patch_size
        self.save_path=save_path

    def run_trainer(self):

        if self.notebook:
            from tqdm.notebook import tqdm, trange
        else:
            from tqdm import tqdm, trange

        progressbar = trange(self.epochs, desc='Progress')
        scheduler = torch.optim.lr_scheduler.StepLR(self.G_optimizer, step_size=10, gamma=0.1)
        for i in progressbar:
            """Epoch counter"""
            self.epoch += 1  # epoch counter
            
            # save networks every 10 epochs
            if self.epoch %5==0:
                save_G_network(self.save_path,self.generator,self.epoch)
                save_D_network(self.save_path,self.discriminator, self.epoch)
            print(progressbar)

            """Training block"""
            self._train()

            """Validation block"""
            if self.validation_DataLoader is not None:
                self._validate()
            scheduler.step()
            print(self.learning_rate)


            """Learning rate scheduler block"""
        return self.training_loss, self.validation_loss, self.learning_rate

    def _train(self):

        if self.notebook:
            from tqdm.notebook import tqdm, trange
        else:
            from tqdm import tqdm, trange
        
        self.generator.to(self.device)
        self.generator.train()  # train mode
        self.discriminator.train()
    
        train_losses = []  # accumulate the losses here
        batch_iter = tqdm(enumerate(self.training_DataLoader), 'Training', total=len(self.training_DataLoader),
                          leave=False)

        n_iter=0
        loss_sum=0
        D_loss_list, G_loss_list=[],[]
        for i, (x, y) in batch_iter:
            
            # Update the generator
            input, target = x.to(self.device), y.to(self.device)  # send to device (GPU or CPU)
            input_dwi=torch.squeeze(input[:,:,0:64,:,:])
            #input_dwi=torch.squeeze(input)
            self.G_optimizer.zero_grad()  # zerograd the generator parameters
            pred = self.generator(input_dwi)  # one forward pass for the generator
            target=target.reshape(x.shape[0],1,self.patch_size,self.patch_size)
            
            loss = MSELoss(pred, target)  # calculate loss
            loss_cort=MSELossCortical(pred,target,torch.squeeze(input[:,:,63,:,:]))
            loss_value = loss.item()
            train_losses.append(loss_value)
            batch_iter.set_description(f'Training: (loss{loss_value:.4f})')  # update progressbar

            nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=0.01, norm_type=2)

            print(batch_iter)
            
            loss_sum+=loss.item()
           # writer.add_scalar('Loss/train', loss.item(), n_iter)
            n_iter=n_iter+1

            # Update the discriminator
            self.D_optimizer.zero_grad()
            #self.discriminator.zero_grad()
            real_images=y.to(self.device)
            
            output_real=self.discriminator(real_images) # put real images into discrimiator and get output
            output_fake=self.discriminator(pred.detach()) # put generated images (pred) into discriminator and get output
            gradient_penalty=cal_gradient_penalty(self.discriminator,'cuda',real_images,pred.detach())
            
            D_total_loss=DiscriminatorLoss(output_real,output_fake,gradient_penalty)
            D_loss_list.append(D_total_loss)
           # print(torch.autograd.grad(D_total_loss, self.discriminator.parameters(), retain_graph=True,create_graph=True,allow_unused=True))
            D_total_loss.backward(retain_graph=True)
            torch.autograd.set_detect_anomaly(True)
            self.D_optimizer.step()
            
            real_images=y.to(self.device)
            
            output_real=self.discriminator(real_images) # put real images into discrimiator and get output
            output_fake=self.discriminator(pred.detach()) # put generated images (pred) into discriminator and get output
            gradient_penalty=cal_gradient_penalty(self.discriminator,'cuda',real_images,pred.detach())
            
            D_total_loss=DiscriminatorLoss(output_real,output_fake,gradient_penalty)
            D_loss_list.append(D_total_loss)
            
            #D_total_loss.backward(retain_graph=True)
            

            
            # BRC 
            gFyfy = 0  
            gfyfy = 0  
            
            #self.G_optimizer.zero_grad()
            gen_output=self.discriminator(pred)
            G_loss=GeneratorLoss(gen_output)
            G_loss_list.append(G_loss)
            
            F = G_loss  # 生成器loss
            f = D_total_loss # 全局判别器loss

      

            dfyP = torch.autograd.grad(f, self.discriminator.parameters(), retain_graph=True,create_graph=True)
            dFyP = torch.autograd.grad(F, self.discriminator.parameters(), retain_graph=True,create_graph=True)
            for Fy, fy in zip(dFyP, dfyP):
                gFyfy = gFyfy + torch.sum(Fy * fy)
                gfyfy = gfyfy + torch.sum(fy * fy) + 1e-10

            
            GN_loss = -gFyfy.detach() / gfyfy.detach() * f
           # print(torch.autograd.grad(GN_loss, self.discriminator.parameters(), retain_graph=True,create_graph=True,allow_unused=True))
            GN_loss.backward()
            #print(GN_loss)
            #print(torch.autograd.grad(GN_loss, self.generator.parameters(), retain_graph=True,create_graph=True,allow_unused=True))


            G_loss+=self.w1*loss
            #print(torch.autograd.grad(G_loss, self.generator.parameters(), retain_graph=True,create_graph=True,allow_unused=True))
            G_loss+=self.w2*loss_cort
            G_loss.backward()
           
            

            self.D_optimizer.step()
            self.G_optimizer.step()
             

        self.training_loss.append(np.mean(train_losses))
        #self.learning_rate.append(self.G_optimizer.param_groups[0]['lr'])
        
        batch_iter.close()
    
    def _validate(self):

        if self.notebook:
            from tqdm.notebook import tqdm, trange
        else:
            from tqdm import tqdm, trange

        self.generator.eval()  # evaluation mode
        valid_losses = []  # accumulate the losses here
        batch_iter = tqdm(enumerate(self.validation_DataLoader), 'Validation', total=len(self.validation_DataLoader),
                          leave=False)
        n_iter=0
        loss_sum=0
        for i, (x, y) in batch_iter:
            
            input, target = x.to(self.device), y.to(self.device)  # send to device (GPU or CPU)
            #print(x.shape)
            input_dwi=torch.squeeze(input[:,:,0:64,:,:])
            #input_dwi=torch.squeeze(input)
            target=target.reshape(x.shape[0],1,self.patch_size,self.patch_size)

            with torch.no_grad():
                pred = self.generator(input_dwi)
               # out=torch.nn.Sigmoid()(out)
                loss =MSELoss(pred, target)
                loss_value = loss.item()
                loss_sum+=loss.item()
                valid_losses.append(loss_value)

                batch_iter.set_description('Validation: (loss {loss_value:.4f})')
               # writer.add_scalar('Loss/test', loss.item(), n_iter)
                n_iter=n_iter+1
        print(loss_sum/len(self.validation_DataLoader))
        self.validation_loss.append(np.mean(valid_losses))

        batch_iter.close()