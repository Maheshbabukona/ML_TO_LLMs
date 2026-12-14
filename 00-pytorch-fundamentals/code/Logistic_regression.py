import torch
import torch.nn as nn
import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#0 prepare data

bc = datasets.load_breast_cancer() # binary classification cancer dataset
X,y = bc.data, bc.target

n_samples, n_features = X.shape

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=1234)

#scale the features
sc = StandardScaler() # standardizes the data -- zeros the mean and makes unit variance
X_train = sc.fit_transform(X_train) # learns and fits parameters
X_test = sc.transform(X_test) # since parameters are already learned by mode -- it can just transform

#convert all values into tensors
X_train = torch.from_numpy(X_train.astype(np.float32))
X_test = torch.from_numpy(X_test.astype(np.float32))
y_train = torch.from_numpy(y_train.astype(np.float32))
y_test = torch.from_numpy(y_test.astype(np.float32))

#reshape the y tensors
y_train = y_train.view(y_train.shape[0],1)
y_test = y_test.view(y_test.shape[0],1)

#1 Model
# f =wx+b, sigmoid at the end

# creating custom neural network model using oop 
class Logisticregression(nn.Module):

    def __init__(self, n_input_features):
        super(Logisticregression,self).__init__()

        self.Linear = nn.Linear(n_features,1) # -- creates a linear layer that inputs n_features, outputs 1 
    def forward(self,x):
        y_pred = torch.sigmoid(self.Linear(x)) # - uses the layer created on x -- so performs y=wx+b
        return y_pred
    

model = Logisticregression(n_features)

#2 Loss and optimizer
learning_rate = 0.01
criterion = nn.BCELoss() # Binary cross entropy
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate)

#3 training loop
num_epoch = 100
for epoch in range(num_epoch):
    #forward pass
    y_pred = model(X_train)
    loss = criterion(y_pred,y_train)

    #backward pass
    loss.backward()

    #update weights
    optimizer.step()

    #zero gradient
    optimizer.zero_grad()

    if (epoch+1)%10 ==0:
        print(f'epoch: {epoch+1}, loss = {loss.item():.4f}')

with torch.no_grad():
    y_pred = model(X_test)
    y_pred_cls = y_pred.round() # y_pred gets values between 0<->1 to make them round to 0/1 to calc accuracy
    acc = y_pred_cls.eq(y_test).sum() / float(y_test.shape[0])
    print(f'accuracy = {acc:.4f}')


