"""Fictional, inert HTTP captures used in the academic demonstration."""

EXAMPLES = {
    "browse": (
        "Ordinary catalog GET",
        "GET /catalog?page=2 HTTP/1.1\nHost: example.com\n\n",
    ),
    "head": (
        "Short HEAD request",
        "HEAD / HTTP/1.1\nHost: example.com\n\n",
    ),
    "form": (
        "Form POST with a synthetic anomaly-marker placeholder",
        "POST /feedback HTTP/1.1\nHost: example.com\n"
        "Content-Type: application/x-www-form-urlencoded\n\n"
        "message=DEMO_PLACEHOLDER&category=research",
    ),
    "unseen": (
        "Longer GET with intentionally unusual invented terms",
        "GET /example-zypholume/folio-velquinox?shade=prismaveld&edition=quartzfolio HTTP/1.1\n"
        "Host: example.com\n\n",
    ),
    "empty": ("Empty input for validation", ""),
    "malformed": ("Malformed request line for validation", "GET /catalog\n\n"),
}
