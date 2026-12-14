# NeuralNetwork by Vystyk

A fully connected neural network written from scratch in Java (2018) that learns to read MNIST handwritten digits, with a JavaFX window that shows training live.

## Run it

You need JDK 17 or newer (JDK 21 recommended, for example Eclipse Temurin). Gradle and JavaFX are downloaded automatically on the first run.

Windows (Command Prompt or PowerShell, from the repo folder):

```
gradlew.bat run
```

Mac or Linux:

```
./gradlew run
```

The MNIST data is already in `data/MNIST`. Training logs are written to `logs/`.
