```bash
# Build: trains and evaluates the model during the build (fails if accuracy < 0.9)
docker build -t lab1:v2 .

# Predict (default example, or pass your own 4 measurements)
docker run --rm lab1:v2
docker run --rm lab1:v2 6.7 3.0 5.8 2.2

# Stricter quality gate
docker build --build-arg MIN_ACCURACY=0.95 -t lab1:v2 .

# Retrain and keep the model on your machine
docker build --target trainer -t lab1-trainer:v2 .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" lab1-trainer:v2

# Save the image to a file
docker save lab1:v2 > my_image.tar
```

See [CHANGES.md](CHANGES.md) for what changed from the original lab.
