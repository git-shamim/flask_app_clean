from flask import Blueprint, render_template

dashboards_bp = Blueprint("dashboards", __name__)

dashboards_data = {
    "google-trends-international-top-terms": {
        "title": "Google Trends: International Top Terms",
        "description": "Interactive view of top global search terms and trend momentum across countries and topics.",
        "primary_url": "https://lookerstudio.google.com/reporting/5a305dc4-6055-4c99-83ff-9bc1e795e3c9",
        "embed_url": "https://lookerstudio.google.com/embed/reporting/5a305dc4-6055-4c99-83ff-9bc1e795e3c9",
        "image": "images/dashboards/google_search.jpg"
    },
    "bitcoin-dashboard": {
        "title": "Bitcoin Dashboard",
        "description": "Track Bitcoin trends and market signals through an interactive Looker Studio dashboard.",
        "primary_url": "https://lookerstudio.google.com/reporting/f5e631f8-0b39-4c7c-8023-697766792f39",
        "embed_url": "https://lookerstudio.google.com/embed/reporting/f5e631f8-0b39-4c7c-8023-697766792f39",
        "image": "images/dashboards/crypto.jpg"
    }
}


@dashboards_bp.route("/dashboards")
def dashboard_list():
    return render_template("dashboards.html", dashboards=dashboards_data)

@dashboards_bp.route("/dashboards/<dashboard_name>")
def dashboard_view(dashboard_name):
    dashboard = dashboards_data.get(dashboard_name)
    if not dashboard:
        return render_template("404.html"), 404
    return render_template("dashboard_view.html", **dashboard)
