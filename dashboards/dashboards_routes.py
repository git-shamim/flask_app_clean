from flask import Blueprint, render_template

dashboards_bp = Blueprint("dashboards", __name__)

dashboards_data = {
    "google-trends-international-top-terms": {
        "title": "Google Trends: International Top Terms",
        "description": "Interactive view of top global search terms and trend momentum across countries and topics.",
        "primary_url": "https://lookerstudio.google.com/reporting/fdda29be-785c-42a1-82e3-74e5d281936c",
        "embed_url": "https://lookerstudio.google.com/embed/reporting/fdda29be-785c-42a1-82e3-74e5d281936c",
        "image": "images/dashboards/google_search.jpg"
    },
    "bitcoin-dashboard": {
        "title": "Bitcoin Dashboard",
        "description": "Track Bitcoin trends and market signals through an interactive Looker Studio dashboard.",
        "primary_url": "https://lookerstudio.google.com/reporting/1d266ea0-65d4-4cbb-b38a-70ed1b02a5fe",
        "embed_url": "https://lookerstudio.google.com/embed/reporting/1d266ea0-65d4-4cbb-b38a-70ed1b02a5fe",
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
