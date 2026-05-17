FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir -r requirements.txt && pip install -e .
CMD ["python", "scripts/make_demo_data.py", "--output", "data/demo_autoimmune_sample.csv"]
