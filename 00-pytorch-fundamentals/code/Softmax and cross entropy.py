import torch
import torch.nn as nn
import numpy as np

#softmax

#using numpy
def softmax(x):
    return np.exp(x)/np.sum(np.exp(x),axis=0)

x=np.array([2.0,1.0,1.1])
print(softmax(x))

#using torch
x = torch.tensor([2.0,1.0,0.1])
outputs = torch.softmax(x,dim=0)
print(outputs)

#Cross entropy

#using numpy
def crossentropy(actual, predicted):
    loss = -np.sum(actual*np.log(predicted))
    return loss

Y = np.array([1,0,0])
Y_pred_goood = np.array([0.7,0.2,0.1])
Y_pred_bad = np.array([0.1,0.3,0.6])

l1 = crossentropy(Y,Y_pred_goood)
l2 = crossentropy(Y,Y_pred_bad)

print(l1,l2)

#using pytorch
## nn.CrossEntropyLoss already applies - ll.logsoftmax + ll.NLLLoss(negative log likelihood loss) --> No softmax in last layer... 

loss = nn.CrossEntropyLoss()
Y=torch.tensor([0]) #->actual output only 1 value -- which class
Y_pred_good = torch.tensor([[2.0,1.0,0.1]]) # Lets say there are 3 classes -- thats why three outputs - prob for each class
Y_pred_bad = torch.tensor([[0.5,2.0,0.3]]) # same way here -- thing to note is -- if softmax is not applied -- you get raw logits for each sample

L1 = loss(Y_pred_good,Y)
L2 = loss(Y_pred_bad,Y)

print(f'with torch {L1,L2}')

_,predictions = torch.max(Y_pred_good,1)
_,pred_bad = torch.max(Y_pred_bad,1)

print(predictions,pred_bad)
