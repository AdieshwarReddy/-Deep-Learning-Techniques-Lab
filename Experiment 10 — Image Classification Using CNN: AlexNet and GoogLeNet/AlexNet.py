"""
Experiment 10A: AlexNet Image Classification

CIFAR-10-adapted AlexNet architecture.
"""

import argparse

import tensorflow as tf

from tensorflow.keras import layers, models

from common import (
    create_augmentation,
    run_experiment,
    NUM_CLASSES,
    EPOCHS,
    BATCH_SIZE
)


# Construct AlexNet

def build_alexnet():

    model = models.Sequential([

        layers.Input(
            shape=(32, 32, 3)
        ),

        # Training-only augmentation

        create_augmentation(),

        # Resize input images

        layers.Resizing(64, 64),

        # Convolution Layer 1

        layers.Conv2D(

            filters=64,

            kernel_size=(5, 5),

            strides=2,

            padding="same",

            activation="relu"

        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convolution Layer 2

        layers.Conv2D(

            filters=192,

            kernel_size=(3, 3),

            padding="same",

            activation="relu"

        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convolution Layer 3

        layers.Conv2D(

            filters=384,

            kernel_size=(3, 3),

            padding="same",

            activation="relu"

        ),

        # Convolution Layer 4

        layers.Conv2D(

            filters=256,

            kernel_size=(3, 3),

            padding="same",

            activation="relu"

        ),

        # Convolution Layer 5

        layers.Conv2D(

            filters=256,

            kernel_size=(3, 3),

            padding="same",

            activation="relu"

        ),

        layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convert feature maps into a vector

        layers.Flatten(),

        # Fully Connected Layer 1

        layers.Dense(
            512,
            activation="relu"
        ),

        layers.Dropout(0.5),

        # Fully Connected Layer 2

        layers.Dense(
            256,
            activation="relu"
        ),

        layers.Dropout(0.5),

        # Classification Layer

        layers.Dense(

            NUM_CLASSES,

            activation="softmax"

        )

    ], name="AlexNet_CIFAR10")

    return model


# Main program

def main():

    parser = argparse.ArgumentParser(
        description="Train AlexNet on CIFAR-10"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:

        parser.error(
            "Epochs and batch size must be positive."
        )

    run_experiment(

        build_model=build_alexnet,

        model_name="AlexNet",

        epochs=args.epochs,

        batch_size=args.batch_size

    )


if __name__ == "__main__":

    main()
