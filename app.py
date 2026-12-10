"""Urban Intelligence - AI-Powered City Brain Flask Application Entry Point."""

from pathlib import Path
from flask import Flask, jsonify, request
from config import Config
from routes.pages import pages_bp
from routes.api_core import api_core_bp
from routes.api_domains import api_domains_bp
from routes.api_intelligence import api_intel_bp

_BASE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_BASE_DIR / "templates"),
        static_folder=str(_BASE_DIR / "static"),
    )
    app.config.from_object(Config)

    app.register_blueprint(pages_bp)
    app.register_blueprint(api_core_bp)
    app.register_blueprint(api_domains_bp)
    app.register_blueprint(api_intel_bp)

    @app.after_request
    def add_cache_headers(response):
        if request.method == "GET" and response.status_code == 200:
            p = request.path
            if p.startswith("/api/digital-twin/wards") or p.startswith("/static/"):
                response.headers.setdefault("Cache-Control", "public, max-age=86400")
            elif p.startswith("/api/") and not p.startswith("/api/report/pdf"):
                response.headers.setdefault("Cache-Control", "public, max-age=300, stale-while-revalidate=600")
        return response

    @app.errorhandler(404)
    def not_found(err):
        return jsonify({"error": "Resource not found", "details": str(err)}), 404

    @app.errorhandler(500)
    def server_error(err):
        return jsonify({"error": "Internal server error", "details": str(err)}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=Config.PORT, debug=Config.DEBUG)
