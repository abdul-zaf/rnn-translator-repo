FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
RUN pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install fastapi uvicorn pydantic

# Copy all project files
COPY . .

# Expose the API port
EXPOSE 8000

# Start the API server
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
