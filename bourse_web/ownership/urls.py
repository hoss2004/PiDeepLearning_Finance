from django.urls import path

from . import api, views

app_name = "ownership"
urlpatterns = [
    path("", views.home, name="home"),
    path("companies/", views.listed, name="listed"),
    path("search/", views.search, name="search"),
    path("e/<path:node_id>", views.entity, name="entity"),
    path("records/<path:node_id>", views.records, name="records"),
    path("connections/", views.connections, name="connections"),
    path("pairs/", views.pairs, name="pairs"),
    path("shocks/", views.shocks, name="shocks"),
    path("forecast/", views.forecast, name="forecast"),
    path("exposure/", views.exposure, name="exposure"),
    path("assistant/", views.assistant_home, name="assistant"),
    path("assistant/new/", views.assistant_new, name="assistant-new"),
    path("assistant/<str:cid>/", views.chat, name="chat"),
    path("assistant/<str:cid>/ask/", views.chat_ask, name="chat-ask"),
    path("assistant/<str:cid>/report.pdf", views.chat_pdf, name="chat-pdf"),
    path("updates/", views.updates, name="updates"),            # operator: weekly update status
    # JSON API
    path("api/", api.index, name="api-index"),
    path("api/entities/", api.find, name="api-find"),
    path("api/connections/", api.connections, name="api-connections"),
    path("api/listed-pairs/", api.pairs, name="api-pairs"),
    path("api/forecast/", api.forecast, name="api-forecast"),
    path("api/exposure/", api.exposure, name="api-exposure"),
    path("api/documents/", api.search_documents, name="api-documents"),
    path("api/conversations/", api.conversations, name="api-conversations"),
    path("api/conversations/<str:cid>/", api.conversation, name="api-conversation"),
    path("api/entities/<path:node_id>/ties/<str:section>/", api.ties, name="api-ties"),
    path("api/entities/<path:node_id>/group/", api.group, name="api-group"),
    path("api/entities/<path:node_id>/listed-ties/", api.listed_ties, name="api-listed-ties"),
    path("api/entities/<path:node_id>/prices/", api.prices, name="api-prices"),
    path("api/entities/<path:node_id>/shocks/", api.shocks, name="api-shocks"),
    path("api/entities/<path:node_id>/dividends/", api.dividends, name="api-dividends"),
    path("api/entities/<path:node_id>/publications/", api.publications, name="api-publications"),
    path("api/entities/<path:node_id>/events/", api.events, name="api-events"),
    path("api/entities/<path:node_id>/funds/", api.funds, name="api-funds"),
    path("api/entities/<path:node_id>/", api.overview, name="api-overview"),
]
