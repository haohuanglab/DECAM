# -*- coding: utf-8 -*-
"""
Created on Sat Oct 15 18:06:30 2022

@author: tianj
"""
import torch
import torch.autograd as autograd

# MSE Loss 
def MSELoss(yhat,y):
    #pdb.set_trace()
    return torch.sum((yhat-y)**2)/(2*y.shape[0])

# Potential cortical region loss function 
def MSELossCortical(yhat,y,mask):
    return torch.sum((torch.mul(yhat,mask)-torch.mul(y,mask))**2)/(2*y.shape[0])

# Discriminator loss
def DiscriminatorLoss(output_real,output_fake, gradient_penalty):
    D_loss_real=output_real.mean()
    D_loss_fake=output_fake.mean()
    D_total_loss=-(D_loss_real-D_loss_fake)+gradient_penalty*0.1
    return D_total_loss

# Generator loss
def GeneratorLoss(gen_output):
    G_loss=-gen_output.mean()
    return G_loss

def cal_gradient_penalty(netD, device,real_images, fake_images):
    alpha = torch.rand(real_images.size(0), 1, 1,1)
    alpha = alpha.expand(real_images.size())
    alpha = alpha.cuda() 

    interpolates = alpha * real_images + ((1 - alpha) * fake_images)

    interpolates = interpolates.cuda()
    interpolates = autograd.Variable(interpolates, requires_grad=True)

    disc_interpolates = netD(interpolates)

    gradients = autograd.grad(outputs=disc_interpolates, inputs=interpolates,
                              grad_outputs=torch.ones(disc_interpolates.size()).cuda())
    gradients=torch.stack(list(gradients),dim=0)

    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


