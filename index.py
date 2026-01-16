import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Silences TF logs
import numpy as np
from keras.datasets import mnist
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

w = np.random.randn(784,10) * 0.01
b = np.zeros((1,10))

def softmax(s):
    shift_s = s - np.max(s , axis=1, keepdims=True)
    exps = np.exp(shift_s)
    return exps / np.sum(exps , axis=1 , keepdims=True)

def compute_loss(probs , y_batch):
    num_exp = probs.shape[0]
    correct = -np.log(probs[range(num_exp) , y_batch])
    data_loss = np.sum(correct)/ num_exp 
    return data_loss

def load_and_prep_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.reshape(x_train.shape[0],-1).astype('float32')
    x_test = x_test.reshape(x_test.shape[0],-1).astype('float32')

    x_train /= 255
    x_test /= 255
    return x_train , y_train , x_test , y_test

x_train, y_train, x_test, y_test = load_and_prep_data()
batch_x = x_test[:100]
y_batch = y_test[:100]
score = (batch_x @ w )+b
probs = softmax(score)

loss = compute_loss(probs, y_batch)




print(f"batch shape {batch_x}")
print(f"W shape = {w.shape}")
print(f"score shape  {score.shape}")
print(probs[0])
print(f"Current Batch Loss: {loss:.4f}")

# learning from here

num_exp = batch_x.shape[0]
y = np.zeros((num_exp,10))
y[range(num_exp) , y_test[:100]] =1

dz = (probs -y ) /num_exp
dw= np.dot(batch_x.T ,dz)
db = np.sum(dz , axis=0 , keepdims=True)

learning_rate=0.1
w =w- learning_rate*dw
b = b- learning_rate*db

new_score = (batch_x @ w)+b 
new_probs= softmax(new_score)
new_loss = compute_loss(new_probs , y_test[:100])

print(f"New Loss after 1 step: {new_loss:.4f}")


# Elite Training Loop Setup
learning_rate = 0.5 # Increased for faster convergence on MNIST
for i in range(1000):
    # --- Forward Pass ---
    scores = (batch_x @ w) + b
    probs = softmax(scores)
    
    # --- Compute Loss ---
    loss = compute_loss(probs, y_test[:100])
    
    # --- Backward Pass ---
    dz = (probs - y) / 100
    dw = batch_x.T @ dz
    db = np.sum(dz, axis=0, keepdims=True)
    
    # --- Update ---
    w -= learning_rate * dw
    b -= learning_rate * db
    
    if i % 20 == 0:
        print(f"Iteration {i}: Loss {loss:.4f}")