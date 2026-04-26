# Build argument
ARG BUILD_TYPE=full

# Build stage - Mock (lightweight, no torch)
FROM python:3.12-slim-bookworm AS builder-mock

WORKDIR /app
COPY requirements-mock.txt .

# Install only essential dependencies
RUN pip install --no-cache-dir -r requirements-mock.txt

# Runtime stage - Mock
FROM python:3.12-slim-bookworm AS runtime-mock

RUN useradd -m abysssocial
USER abysssocial

WORKDIR /app

COPY --from=builder-mock /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY src ./src
COPY in ./in

ENV PYTHONPATH=/app
ENV MOCK_MODE=mock

EXPOSE 5005
CMD ["python", "-u", "src/app.py"]

# Build stage - Full (with torch)
FROM python:3.12-bookworm AS builder-full

# Set the working directory and copy the requirements file
WORKDIR /app
COPY requirements.txt .

# Install CPU-only torch first
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install requirements but prevent CUDA torch from being pulled in
RUN pip install --no-cache-dir -r requirements.txt

# Force CPU torch back (overrides any CUDA reinstall from dependencies)
RUN pip install --no-cache-dir --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Remove CUDA libs from site-packages to reduce layer size
RUN find /usr/local/lib/python3.12/site-packages/nvidia -name "*.so*" -delete 2>/dev/null || true
RUN rm -rf /usr/local/lib/python3.12/site-packages/nvidia/cuda* \
           /usr/local/lib/python3.12/site-packages/nvidia/cublas \
           /usr/local/lib/python3.12/site-packages/nvidia/cudnn \
           /usr/local/lib/python3.12/site-packages/nvidia/cusolver \
           /usr/local/lib/python3.12/site-packages/nvidia/cufft \
           /usr/local/lib/python3.12/site-packages/triton 2>/dev/null || true

# Runtime stage - Full
FROM python:3.12-slim-bookworm AS runtime-full

# Create a non-root user to run the application (good practice for security)
RUN useradd -m abysssocial
USER abysssocial

WORKDIR /app

# Copy only the necessary files from the builder stage to reduce image size
COPY --from=builder-full /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages

# Copy application code and other necessary files
COPY src ./src
COPY in ./in

# Set the PYTHONPATH for the users_consts file
ENV PYTHONPATH=/app

# Expose the port and set the run command
EXPOSE 5005
CMD ["python", "-u", "src/app.py"]

# Choose runtime based on build argument
FROM runtime-${BUILD_TYPE} as final
