import tensorflow as tf

mnist = tf.keras.datasets.fashion_mnist
(training_images, training_labels), (test_images, test_labels) = mnist.load_data()

import matplotlib.pyplot as plt
plt.imshow(training_images[0])
# print(training_labels[0])
# print(training_images[0])

training_images = training_images / 255.0
test_images = test_images / 255.0

model = tf.keras.models.Sequential([tf.keras.layers.Flatten(),
                                    tf.keras.layers.Dense(1024, activation=tf.nn.relu),
                                    tf.keras.layers.Dense(10, activation=tf.nn.softmax)])

model.compile(optimizer = tf.keras.optimizers.Adam(),
              loss = 'sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(training_images, training_labels, epochs=5)

model.evaluate(test_images, test_labels)


# EXERCISE 1

classifications = model.predict(test_images)
print(classifications[0])
print(test_labels[0])


# EXERCISE 2 : Experiment with different values for the dense layer with 512 neurons.


# EXERCISE 3: Remove Flatten() layer.

# EXERCISE 4: Consider the final (output) layers. Why are there 10 of them? What would happen if you had a different amount than 10?

# EXERCISE 5: Before training, we normalized the data, going from values that were 0 through 255 to values that were 0 through 1. What would be the impact of removing that?
