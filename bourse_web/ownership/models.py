"""Conversations with the assistant and documents it read on the spot (the rest of the app's data is the data folder, not
the database)."""
from django.conf import settings
from django.db import models
from django.urls import reverse


class Conversation(models.Model):
    id = models.CharField(primary_key=True, max_length=40)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL,
                             related_name="ownership_conversations")
    title = models.CharField(max_length=300, blank=True, help_text="first question")
    profile = models.CharField(max_length=10, help_text="none | cloud | gpu")
    model = models.CharField(max_length=100, blank=True)
    focus = models.CharField(max_length=400, blank=True, help_text="company of the last answer (follow-up questions)")
    data_date = models.CharField(max_length=20, blank=True)
    created = models.DateTimeField(auto_now_add=True)
    updated = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated"]

    def __str__(self):
        return self.title or self.id

    def get_absolute_url(self):
        return reverse("ownership:chat", args=[self.id])


class Turn(models.Model):
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="turns")
    position = models.IntegerField()
    question = models.TextField()
    answer = models.TextField(blank=True)
    sources = models.JSONField(default=list, blank=True)
    citation_check = models.JSONField(default=dict, blank=True)
    suggestions = models.JSONField(default=list, blank=True)
    calls = models.JSONField(default=list, blank=True, help_text="tools called, with their results (for the PDF)")
    seconds = models.FloatField(null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["conversation", "position"]
        constraints = [models.UniqueConstraint(fields=["conversation", "position"], name="ownership_one_turn_per_position")]

    @property
    def tools(self) -> list[str]:
        return [c.get("tool", "") for c in self.calls]


class ProvisionalReading(models.Model):
    """A document the assistant's model read on the spot (not yet in the graph): its checked links, reused by later
    questions about the same document with the same model."""
    doc_id = models.CharField(max_length=300)
    model = models.CharField(max_length=100)
    read_at = models.CharField(max_length=20)
    seconds = models.FloatField(null=True, blank=True)
    source = models.CharField(max_length=100, blank=True)
    document = models.CharField(max_length=500, blank=True)
    date = models.CharField(max_length=20, blank=True)
    links = models.JSONField(default=list, blank=True)
    dropped_by_checks = models.IntegerField(default=0)

    class Meta:
        ordering = ["-id"]
        constraints = [models.UniqueConstraint(fields=["doc_id", "model"], name="ownership_one_reading_per_model")]

    def __str__(self):
        return f"{self.document} ({self.model})"

    FIELDS = ("doc_id", "model", "read_at", "seconds", "source", "document", "date", "links", "dropped_by_checks")

    def as_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.FIELDS}


class DatabaseCache:
    """engine.provisional's cache, kept in the database (survives restarts and data updates)."""

    def get(self, doc_id: str, model: str) -> dict | None:
        r = ProvisionalReading.objects.filter(doc_id=doc_id, model=model).first()
        return r.as_dict() if r else None

    def put(self, rec: dict) -> None:
        ProvisionalReading.objects.update_or_create(
            doc_id=rec["doc_id"], model=rec["model"],
            defaults={f: rec.get(f) for f in ProvisionalReading.FIELDS if f not in ("doc_id", "model")})
