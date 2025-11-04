# Use a slim Python base image
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies (optional: fonts, locales, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY streamapp/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app source
COPY streamapp/drugsearcher_logo.png .
COPY . .

RUN pip install --no-cache-dir ./code/drugs

# Streamlit runs on port 8501 by default
EXPOSE 8504

# Define entrypoint
CMD ["streamlit", "run", "streamapp/app.py", "--server.address=0.0.0.0", "--server.port=8504"]

