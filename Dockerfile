# Using slim base images are light as they have low image size
FROM python:3.9-slim

# Set the working directory inside the container
# Basically makes /app if it does not already exist, and cd's into it
WORKDIR /app

# Install dependencies
COPY requirements.txt .
# --no-cache-dir since we do not download the requirements multiple times, reduces image size
RUN pip install --no-cache-dir -r requirements.txt

# Copy all files into the container
COPY . .

# Expose the port Cloud Run expects
EXPOSE 8080

# The command to start the API server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]

# Build docker image:
    # docker build -t ai-nexus-api .
# Run docker container:
    # docker run -p 8080:8080 ai-nexus-api
    # http://localhost:8000/x