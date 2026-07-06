# Use Python 3.11 slim (Debian) 
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Copy requirements first to leverage Docker layer cache
COPY requirements.txt .

# Install Python dependencies (manylinux wheels — no build toolchain needed)
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY . .

# Create necessary runtime directories
RUN mkdir -p /app/documents /app/vectorstore /app/logs

# Create a non-root user for security
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

# Expose the port (override with the PORT env var if needed)
EXPOSE 7860

# Health check using Python's stdlib (no extra system packages needed)
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/')" || exit 1

# Default command to run the application
# The app reads the PORT env var if set (defaults to 7860)
CMD ["python", "app.py", "--host", "0.0.0.0"]
