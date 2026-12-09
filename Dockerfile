# Imagen para ejecutar ContaIA en un contenedor (visto en clase: despliegue local con Docker)
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
# La clave se pasa como variable de entorno:  docker run -p 8501:8501 -e GEMINI_API_KEY=... contaia
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
