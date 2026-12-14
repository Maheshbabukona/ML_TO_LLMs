import torch
import torch.nn as nn
import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt

#0 prepare data
X_numpy, y_numpy = datasets.make_regression(n_samples=100,n_features=1,noise=20, random_state=1)

X =torch.from_numpy(X_numpy.astype(np.float32))
y = torch.from_numpy(y_numpy.astype(np.float32)) # shape is 1d 
 
y=y.view(y.shape[0],1) # pytorch returns 2d for output when computed y_pred == y should match that.. thats why we make it [100,1]
n_samples, n_features = X.shape # its shape is [n_samples, n_features]

#1 Model
input_size = n_features
output_size = 1
model = nn.Linear(input_size,output_size)
#2 Loss and optimizer
learning_rate = 0.1
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate)

#3 Training loop

num_epochs = 100
for epoch in range(num_epochs):
    #forward pass and loss
    y_pred = model(X)
    loss = criterion(y_pred,y)

    #backward pass
    loss.backward()
    #update
    optimizer.step()

    optimizer.zero_grad()

    if (epoch+1)%10 ==0:
        print(f'epoch: {epoch+1}, loss: {loss.item():.4f}')


#plot
predicted = model(X).detach().numpy() # detach is to remove hte gradients which are set to true -- so that we can convert the tensor back to numpy
plt.plot(X_numpy,y_numpy,'ro')
plt.plot(X_numpy,predicted,'b')
plt.show()