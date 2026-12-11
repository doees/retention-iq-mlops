FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY tests ./tests
COPY .streamlit ./.streamlit

RUN python -m src.train_uplift

EXPOSE 8001 8501 5000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8001"]
