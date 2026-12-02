from django.contrib import admin

from .models import Conversation, ProvisionalReading, Turn


class TurnInline(admin.TabularInline):
    model = Turn
    fields = ("position", "question", "answer", "seconds")
    readonly_fields = fields
    extra = 0


@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = ("id", "title", "user", "profile", "model", "updated")
    inlines = [TurnInline]


@admin.register(ProvisionalReading)
class ProvisionalReadingAdmin(admin.ModelAdmin):
    list_display = ("document", "date", "model", "read_at", "dropped_by_checks")
    search_fields = ("document", "doc_id")
