FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY config ./config
COPY alembic ./alembic
COPY alembic.ini ./
COPY tests ./tests
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

ENV TRADING_AGENT_MODE=paper
ENV TRADING_AGENT_ENABLE_LIVE=false
EXPOSE 8000
CMD ["uvicorn", "trading_agent.app:app", "--host", "0.0.0.0", "--port", "8000"]
