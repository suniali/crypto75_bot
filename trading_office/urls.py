from django.urls import path
from . import api_views, views

app_name = "trading_office"

urlpatterns = [
    path("office/", views.command_room_view, name="command_room"),
    path("api/office/state/", api_views.office_state, name="office_state"),
    path("api/office/desks/", api_views.desks_collection, name="desks_collection"),
    path("api/office/agents/", api_views.agents_collection, name="agents_collection"),
    path("api/office/work-items/", api_views.create_and_run_work_item, name="create_and_run_work_item"),
    path("api/office/handoff/", api_views.handoff_work_item, name="handoff_work_item"),
    path(
        "api/office/approvals/<int:approval_id>/resolve/",
        api_views.resolve_approval,
        name="resolve_approval",
    ),
    path(
        "api/office/agents/<int:agent_id>/watch/",
        api_views.configure_agent_watch,
        name="configure_agent_watch",
    ),
    path("api/office/tick/", api_views.office_tick, name="office_tick"),
    path("api/office/agents/<int:agent_id>/process-queue/", api_views.agent_process_queue, name="agent_process_queue"),
    path("api/office/work-items/<int:work_item_id>/delete/", api_views.delete_work_item, name="office_delete_work_item"),
    path(
        "api/office/agents/<int:agent_id>/fire/",
        api_views.fire_agent,
        name="office_fire_agent",
    ),
    path(
        "api/office/desks/<int:desk_id>/delete/",
        api_views.delete_desk,
        name="office_delete_desk",
    ),
]