import matplotlib.pyplot as plt

loss = [2.3,1.8,1.4,1.1,0.9]

plt.plot(loss)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.show()