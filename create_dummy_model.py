import tensorflow as tf
from tensorflow.keras import layers, models

# Read labels to determine num_classes
with open('labels.txt', 'r') as f:
    labels = [l.strip() for l in f.readlines() if l.strip()]
num_classes = len(labels) if labels else 10

# Build a tiny model compatible with app input (255x255x3)
model = models.Sequential([
    layers.Input(shape=(255,255,3)),
    layers.Rescaling(1./255),
    layers.Conv2D(8, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy')
model.save('dog_breed_classifier_model.h5')
print(f"Saved dummy model 'dog_breed_classifier_model.h5' with {num_classes} classes")
