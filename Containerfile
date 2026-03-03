# Build stage
FROM python:3.12-bookworm AS builder

WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Runtime stage
FROM python:3.12-slim-bookworm AS runtime

RUN useradd -m abysssocial
USER abysssocial

WORKDIR /app

# Copy the installed Python packages from the builder stage
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages

# Copy the project source files
COPY src/ .
COPY in/ .

# Environment variable used in the user_consts.py
CMD ["export", "PYTHONPATH=/app"]

EXPOSE 5005

CMD ["python", "app.py"]
