'''
Transforms can be applied to PIL images, tensors, ndarrays, or custom data
during creation of the DataSet

complete list of built-in transforms: 
https://pytorch.org/docs/stable/torchvision/transforms.html

On Images
---------
CenterCrop, Grayscale, Pad, RandomAffine
RandomCrop, RandomHorizontalFlip, RandomRotation
Resize, Scale

On Tensors
----------
LinearTransformation, Normalize, RandomErasing

Conversion
----------
ToPILImage: from tensor or ndrarray
ToTensor : from numpy.ndarray or PILImage

Generic
-------
Use Lambda 

Custom
------
Write own class

Compose multiple Transforms
---------------------------
composed = transforms.Compose([Rescale(256),
                               RandomCrop(224)])
'''

import torch
import torchvision
from torch.utils.data import Dataset
import numpy as np

class WineDataset(Dataset):

    def __init__(self,transform=None):
        xy = np.loadtxt('./Datasets/wine.csv',delimiter=",",skiprows=1)
        self.n_samples = xy.shape[0]

        self.x = xy[:,1:]
        self.y = xy[:,[0]]

        self.transform = transform

    def __getitem__(self, index):
        sample = self.x[index],self.y[index]
        if(self.transform):
            sample = self.transform(sample)
        return sample
    
    def __len__(self):
        return self.n_samples

class ToTensor: #custom tranform classes 
    def __call__(self, sample): # to make this class callable -- this function runs as this class is called.
        inputs, targets = sample
        return torch.from_numpy(inputs), torch.from_numpy(targets)

class Multransform: # custom multiplication as transformationn
    def __init__(self,factor):
        self.factor = factor

    def __call__(self, sample): # to make this class callable -- this function runs as this class is called.
        inputs, targets = sample
        inputs*=self.factor
        return inputs, targets
dataset = WineDataset(transform=ToTensor())
first_data = dataset[0]
features, labels = first_data
print(features,labels)
print(type(features),type(labels))

composed = torchvision.transforms.Compose([ToTensor(),Multransform(4)]) # composed tranformation -- apply both transformations.

dataset = WineDataset(transform=composed)
composed_data = dataset[0]
features, labels = composed_data
print(features, labels)


