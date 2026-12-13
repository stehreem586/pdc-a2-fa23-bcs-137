FROM python:3.11-slim
WORKDIR /app
# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# model.pt and metrics.json are placed in app/ before "docker build"
COPY app/ .
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
