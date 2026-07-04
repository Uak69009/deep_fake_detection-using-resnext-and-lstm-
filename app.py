from flask import Flask
import os
from flask_cors import CORS

# Create the Flask app instance
app = Flask(__name__)  # Webserver gateway interface (WSGI)

# Enable CORS for extension communication
CORS(app)

# Import views after app creation to avoid circular imports
import app.views as views

# Add URL rules
app.add_url_rule(rule="/", endpoint='home', view_func=views.index, methods=['GET', 'POST'])
app.add_url_rule(rule="/detect", endpoint='detect_api', view_func=views.detect_api, methods=['POST'])

# This file is no longer used as the entry point. Use main.py instead.

if __name__ == "__main__":
    # Get port from environment variable (Render sets this) or default to 5000
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
