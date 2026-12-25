
# Code from Chapter 9 of Machine Learning: An Algorithmic Perspective
# by Stephen Marsland (http://seat.massey.ac.nz/personal/s.r.marsland/MLBook.html)

# You are free to use, change, or redistribute the code in any way you wish for
# non-commercial purposes, but please maintain the name of the original author.
# This code comes with no warranty of any kind.

# Stephen Marsland, 2008

# Demonstration of the SOM algorithm on the Wine dataset (and the e-coli dataset)
from pylab import *
from numpy import *
import som

wine = loadtxt('wine.data',delimiter=',')

classes = wine[:,0]
data = wine[:,1:]
data -= mean(data,axis=0)
data /= data.max(axis=0)

#ecoli = loadtxt('shortecoli.data')
#classes = ecoli[:,7:]
#data = ecoli[:,:7]
#data -= mean(data,axis=0)
#data /= data.max(axis=0)

order = list(range(shape(data)[0]))
random.shuffle(order)
split = int(round(shape(data)[0]/2))
train = data[order[:split],:]
target = classes[order[:split]]

test = data[order[split:],:]
ttarget = classes[order[split:]]

net = som.som(15,15,train,eta_b=0.3,eta_n=0.1,nSize=0.5,alpha=1,usePCA=1,useBCs=0,eta_bfinal=0.03,eta_nfinal=0.01,nSizefinal=0.05)
net.somtrain(train,120)

best = zeros(shape(train)[0],dtype=int)

for i in range(shape(train)[0]):
    best[i],activation = net.somfwd(train[i,:])

#print(best)
#print(ttarget)

plot(net.map[0,:],net.map[1,:],'k.',ms=15)
indices = where(target == 1)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'rs',ms=30)
indices = where(target == 2)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'gv',ms=30)
indices = where(target == 3)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'b^',ms=30)
axis([-0.1,1.1,-0.1,1.1])
axis('off')

figure(2)
best = zeros(shape(test)[0],dtype=int)

for i in range(shape(test)[0]):
    best[i],activation = net.somfwd(test[i,:])

plot(net.map[0,:],net.map[1,:],'k.',ms=15)
indices = where(ttarget == 1)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'rs',ms=30)
indices = where(ttarget == 2)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'gv',ms=30)
indices = where(ttarget == 3)[0]
plot(net.map[0,best[indices]],net.map[1,best[indices]],'b^',ms=30)
axis([-0.1,1.1,-0.1,1.1])
axis('off')

show()
