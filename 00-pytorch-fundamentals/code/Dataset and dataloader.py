#libs

import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
import numpy as np
import math

class WineDataset(Dataset):

    def __init__(self):
        xy = np.loadtxt('D:/Learning/Produced/AI Research Path/ML_TO_LLMs/00-pytorch-fundamentals/code/Datasets/wine.csv', delimiter=",",dtype = np.float32,skiprows=1)
        self.x = torch.from_numpy(xy[:,1:])
        self.y = torch.from_numpy(xy[:,[0]])
        self.n_samples = xy.shape[0]



    def __getitem__(self, index):
        # dataset[0]
        return self.x[index],self.y[index]

    def __len__(self):
        return self.n_samples

if __name__ == '__main__':
    dataset = WineDataset()
    dataloader = DataLoader(dataset=dataset,batch_size=4,shuffle=True,num_workers=2)

    #training loop
    num_epochs = 2
    batch_size=4
    total_samples = len(dataset)
    n_iterations = math.ceil(total_samples/batch_size)

    for epoch in range(num_epochs):
        for i,(inputs,labels) in enumerate(dataloader):
            # forward and backward pass, updata weights
            if (i+1)%5==0:
                print(f'epoch {epoch+1}/{num_epochs},step{i+1}/{n_iterations}, inputs {inputs.shape}')

    