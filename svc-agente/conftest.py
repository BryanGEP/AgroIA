"""Permite que pytest encuentre el paquete 'app' sin importar desde donde se invoque."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

# Las pruebas usan las herramientas locales (sin el servidor MCP, que solo corre con el
# lifespan de la app); las pruebas de MCP lo activan por su cuenta (tests/test_mcp.py).
os.environ["MCP_URL"] = ""
