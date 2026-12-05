from flask import Flask
from workers import wsgi

app = Flask(__name__)

@app.get("/")
def index():
    return {"message": "Hello from Flask on Cloudflare Workers!"}

# Required entrypoint mapping for Cloudflare's WSGI server
Default = wsgi.entrypoint(app)
