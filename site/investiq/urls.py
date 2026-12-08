"""Toutes les URL du site : API des modules, fichiers statiques et pages."""
from django.urls import re_path
from django.views.static import serve

import documents_router
import hub_router
import liquidite_router
import macro_router
import ownership_router
import risk_router
import serveur
from investiq.http import urlpatterns as routes

urlpatterns = routes(
    risk_router.router,
    macro_router.router,
    liquidite_router.router,
    ownership_router.router,
    documents_router.router,
    hub_router.router,
    serveur.app,          # API du dividende, du portefeuille, du marché et de l'assistant
) + [
    re_path(r"^static/(?P<path>.*)$", serve, {"document_root": serveur.ICI / "static"}),
] + routes(serveur.pages)
