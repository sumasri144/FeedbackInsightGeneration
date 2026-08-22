FROM python:3.9-slim
WORKDIR /app
# 1) Install necessary system dependencies for building and running the application
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# 2) Update Pip 
RUN pip install --upgrade pip

# 3) Step: DEV LIBRARIES (This layer will always be cached)
COPY requirements-base.txt .
RUN pip install --no-cache-dir -r requirements-base.txt

# 4) Step: APP-SPECIFIC LIBRARIES (This layer will be cached as long as requirements.txt doesn't change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4b) Step: DEV/TEST LIBRARIES (pytest, for `docker compose exec nlp_app pytest`)
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

# 5) Copy the application code into the container
COPY . .

# 6) Expose the port that Streamlit will run on
EXPOSE 8501

# 7) When the container starts, run the Streamlit application
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]