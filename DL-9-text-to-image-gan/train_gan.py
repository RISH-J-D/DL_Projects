import numpy as np
import os

from tensorflow.keras.layers import Dense, Reshape, Flatten
from tensorflow.keras.layers import Conv2D, Conv2DTranspose
from tensorflow.keras.layers import LeakyReLU, BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.datasets import mnist
from tensorflow.keras.optimizers import Adam

os.makedirs("model", exist_ok=True)

# Load MNIST dataset
(X_train, _), (_, _) = mnist.load_data()

X_train = X_train / 127.5 - 1
X_train = np.expand_dims(X_train, axis=3)

img_shape = (28,28,1)
latent_dim = 100


# Generator
def build_generator():

    model = Sequential()

    model.add(Dense(7*7*256, input_dim=latent_dim))
    model.add(LeakyReLU(alpha=0.2))

    model.add(Reshape((7,7,256)))

    model.add(Conv2DTranspose(128, kernel_size=4, strides=2, padding="same"))
    model.add(BatchNormalization())
    model.add(LeakyReLU(alpha=0.2))

    model.add(Conv2DTranspose(64, kernel_size=4, strides=2, padding="same"))
    model.add(BatchNormalization())
    model.add(LeakyReLU(alpha=0.2))

    model.add(Conv2D(1, kernel_size=7, activation="tanh", padding="same"))

    return model


# Discriminator
def build_discriminator():

    model = Sequential()

    model.add(Conv2D(64, kernel_size=3, strides=2, input_shape=img_shape, padding="same"))
    model.add(LeakyReLU(alpha=0.2))

    model.add(Conv2D(128, kernel_size=3, strides=2, padding="same"))
    model.add(LeakyReLU(alpha=0.2))

    model.add(Flatten())
    model.add(Dense(1, activation="sigmoid"))

    return model


generator = build_generator()
discriminator = build_discriminator()

discriminator.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002,0.5),
    metrics=["accuracy"]
)

discriminator.trainable = False

gan = Sequential([generator, discriminator])

gan.compile(
    loss="binary_crossentropy",
    optimizer=Adam(0.0002,0.5)
)


epochs = 2000
batch_size = 64

for epoch in range(epochs):

    noise = np.random.normal(0,1,(batch_size,latent_dim))
    generated_images = generator.predict(noise, verbose=0)

    idx = np.random.randint(0, X_train.shape[0], batch_size)
    real_images = X_train[idx]

    real_labels = np.ones((batch_size,1))
    fake_labels = np.zeros((batch_size,1))

    discriminator.trainable = True

    discriminator.train_on_batch(real_images, real_labels)
    discriminator.train_on_batch(generated_images, fake_labels)

    discriminator.trainable = False

    noise = np.random.normal(0,1,(batch_size,latent_dim))
    gan.train_on_batch(noise, real_labels)

    if epoch % 200 == 0:
        print("Epoch:", epoch)

generator.save("model/generator.h5")

print("Training complete. Model saved.")